#define _POSIX_C_SOURCE 200809L

#include "sioq_format.h"
#include "sioq_math.h"
#include "sioq_hardening.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

_Static_assert(sizeof(sioq_file_header_t) == 256u, "sioq_file_header_t must be 256 bytes");
_Static_assert(sizeof(sioq_tensor_desc_t) == 256u, "sioq_tensor_desc_t must be 256 bytes");
_Static_assert(sizeof(sioq_expert_tier_entry_t) == 32u, "sioq_expert_tier_entry_t must be 32 bytes");
_Static_assert(sizeof(sioq_kv_profile_t) == 16u, "sioq_kv_profile_t must be 16 bytes");
_Static_assert(sizeof(sioq_ple_table_header_t) == 64u, "sioq_ple_table_header_t must be 64 bytes");
_Static_assert(sizeof(sioq_scale_overlay_header_t) == 128u, "sioq_scale_overlay_header_t must be 128 bytes");
_Static_assert(sizeof(sioq_scale_overlay_entry_t) == 192u, "sioq_scale_overlay_entry_t must be 192 bytes");

/* =========================================================================
 * CRC32C (Castagnoli, reflected polynomial 0x82F63B78)
 * ========================================================================= */

static const uint32_t k_crc32c_table[256] = {
    0x00000000u, 0xF26B8303u, 0xE13B70F7u, 0x1350F3F4u, 0xC79A971Fu, 0x35F1141Cu, 0x26A1E7E8u, 0xD4CA64EBu,
    0x8AD958CFu, 0x78B2DBCCu, 0x6BE22838u, 0x9989AB3Bu, 0x4D43CFD0u, 0xBF284CD3u, 0xAC78BF27u, 0x5E133C24u,
    0x105EC76Fu, 0xE235446Cu, 0xF165B798u, 0x030E349Bu, 0xD7C45070u, 0x25AFD373u, 0x36FF2087u, 0xC494A384u,
    0x9A879FA0u, 0x68EC1CA3u, 0x7BBCEF57u, 0x89D76C54u, 0x5D1D08BFu, 0xAF768BBCu, 0xBC267848u, 0x4E4DFB4Bu,
    0x20BD8EDEu, 0xD2D60DDDu, 0xC186FE29u, 0x33ED7D2Au, 0xE72719C1u, 0x154C9AC2u, 0x061C6936u, 0xF477EA35u,
    0xAA64D611u, 0x580F5512u, 0x4B5FA6E6u, 0xB93425E5u, 0x6DFE410Eu, 0x9F95C20Du, 0x8CC531F9u, 0x7EAEB2FAu,
    0x30E349B1u, 0xC288CAB2u, 0xD1D83946u, 0x23B3BA45u, 0xF779DEAEu, 0x05125DADu, 0x1642AE59u, 0xE4292D5Au,
    0xBA3A117Eu, 0x4851927Du, 0x5B016189u, 0xA96AE28Au, 0x7DA08661u, 0x8FCB0562u, 0x9C9BF696u, 0x6EF07595u,
    0x417B1DBCu, 0xB3109EBFu, 0xA0406D4Bu, 0x522BEE48u, 0x86E18AA3u, 0x748A09A0u, 0x67DAFA54u, 0x95B17957u,
    0xCBA24573u, 0x39C9C670u, 0x2A993584u, 0xD8F2B687u, 0x0C38D26Cu, 0xFE53516Fu, 0xED03A29Bu, 0x1F682198u,
    0x5125DAD3u, 0xA34E59D0u, 0xB01EAA24u, 0x42752927u, 0x96BF4DCCu, 0x64D4CECFu, 0x77843D3Bu, 0x85EFBE38u,
    0xDBFC821Cu, 0x2997011Fu, 0x3AC7F2EBu, 0xC8AC71E8u, 0x1C661503u, 0xEE0D9600u, 0xFD5D65F4u, 0x0F36E6F7u,
    0x61C69362u, 0x93AD1061u, 0x80FDE395u, 0x72966096u, 0xA65C047Du, 0x5437877Eu, 0x4767748Au, 0xB50CF789u,
    0xEB1FCBADu, 0x197448AEu, 0x0A24BB5Au, 0xF84F3859u, 0x2C855CB2u, 0xDEEEDFB1u, 0xCDBE2C45u, 0x3FD5AF46u,
    0x7198540Du, 0x83F3D70Eu, 0x90A324FAu, 0x62C8A7F9u, 0xB602C312u, 0x44694011u, 0x5739B3E5u, 0xA55230E6u,
    0xFB410CC2u, 0x092A8FC1u, 0x1A7A7C35u, 0xE811FF36u, 0x3CDB9BDDu, 0xCEB018DEu, 0xDDE0EB2Au, 0x2F8B6829u,
    0x82F63B78u, 0x709DB87Bu, 0x63CD4B8Fu, 0x91A6C88Cu, 0x456CAC67u, 0xB7072F64u, 0xA457DC90u, 0x563C5F93u,
    0x082F63B7u, 0xFA44E0B4u, 0xE9141340u, 0x1B7F9043u, 0xCFB5F4A8u, 0x3DDE77ABu, 0x2E8E845Fu, 0xDCE5075Cu,
    0x92A8FC17u, 0x60C37F14u, 0x73938CE0u, 0x81F80FE3u, 0x55326B08u, 0xA759E80Bu, 0xB4091BFFu, 0x466298FCu,
    0x1871A4D8u, 0xEA1A27DBu, 0xF94AD42Fu, 0x0B21572Cu, 0xDFEB33C7u, 0x2D80B0C4u, 0x3ED04330u, 0xCCBBC033u,
    0xA24BB5A6u, 0x502036A5u, 0x4370C551u, 0xB11B4652u, 0x65D122B9u, 0x97BAA1BAu, 0x84EA524Eu, 0x7681D14Du,
    0x2892ED69u, 0xDAF96E6Au, 0xC9A99D9Eu, 0x3BC21E9Du, 0xEF087A76u, 0x1D63F975u, 0x0E330A81u, 0xFC588982u,
    0xB21572C9u, 0x407EF1CAu, 0x532E023Eu, 0xA145813Du, 0x758FE5D6u, 0x87E466D5u, 0x94B49521u, 0x66DF1622u,
    0x38CC2A06u, 0xCAA7A905u, 0xD9F75AF1u, 0x2B9CD9F2u, 0xFF56BD19u, 0x0D3D3E1Au, 0x1E6DCDEEu, 0xEC064EEDu,
    0xC38D26C4u, 0x31E6A5C7u, 0x22B65633u, 0xD0DDD530u, 0x0417B1DBu, 0xF67C32D8u, 0xE52CC12Cu, 0x1747422Fu,
    0x49547E0Bu, 0xBB3FFD08u, 0xA86F0EFCu, 0x5A048DFFu, 0x8ECEE914u, 0x7CA56A17u, 0x6FF599E3u, 0x9D9E1AE0u,
    0xD3D3E1ABu, 0x21B862A8u, 0x32E8915Cu, 0xC083125Fu, 0x144976B4u, 0xE622F5B7u, 0xF5720643u, 0x07198540u,
    0x590AB964u, 0xAB613A67u, 0xB831C993u, 0x4A5A4A90u, 0x9E902E7Bu, 0x6CFBAD78u, 0x7FAB5E8Cu, 0x8DC0DD8Fu,
    0xE330A81Au, 0x115B2B19u, 0x020BD8EDu, 0xF0605BEEu, 0x24AA3F05u, 0xD6C1BC06u, 0xC5914FF2u, 0x37FACCF1u,
    0x69E9F0D5u, 0x9B8273D6u, 0x88D28022u, 0x7AB90321u, 0xAE7367CAu, 0x5C18E4C9u, 0x4F48173Du, 0xBD23943Eu,
    0xF36E6F75u, 0x0105EC76u, 0x12551F82u, 0xE03E9C81u, 0x34F4F86Au, 0xC69F7B69u, 0xD5CF889Du, 0x27A40B9Eu,
    0x79B737BAu, 0x8BDCB4B9u, 0x988C474Du, 0x6AE7C44Eu, 0xBE2DA0A5u, 0x4C4623A6u, 0x5F16D052u, 0xAD7D5351u,
};

uint32_t sioq_crc32c(const void *data, size_t len, uint32_t init_crc) {
    if (!data || len == 0u) {
        return init_crc;
    }
    const uint8_t *p = (const uint8_t *)data;
    uint32_t crc = ~init_crc;
    for (size_t i = 0; i < len; i++) {
        crc = k_crc32c_table[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
    }
    return ~crc;
}

/* =========================================================================
 * Clean-Room Standalone FIPS 180-4 SHA-256
 * ========================================================================= */

typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t  buf[64];
    size_t   buflen;
} sioq_sha256_ctx_t;

static const uint32_t k_sha256_k[64] = {
    0x428A2F98u, 0x71374491u, 0xB5C0FBCFu, 0xE9B5DBA5u, 0x3956C25Bu, 0x59F111F1u, 0x923F82A4u, 0xAB1C5ED5u,
    0xD807AA98u, 0x12835B01u, 0x243185BEu, 0x550C7DC3u, 0x72BE5D74u, 0x80DEB1FEu, 0x9BDC06A7u, 0xC19BF174u,
    0xE49B69C1u, 0xEFBE4786u, 0x0FC19DC6u, 0x240CA1CCu, 0x2DE92C6Fu, 0x4A7484AAu, 0x5CB0A9DCu, 0x76F988DAu,
    0x983E5152u, 0xA831C66Du, 0xB00327C8u, 0xBF597FC7u, 0xC6E00BF3u, 0xD5A79147u, 0x06CA6351u, 0x14292967u,
    0x27B70A85u, 0x2E1B2138u, 0x4D2C6DFCu, 0x53380D13u, 0x650A7354u, 0x766A0ABBu, 0x81C2C92Eu, 0x92722C85u,
    0xA2BFE8A1u, 0xA81A664Bu, 0xC24B8B70u, 0xC76C51A3u, 0xD192E819u, 0xD6990624u, 0xF40E3585u, 0x106AA070u,
    0x19A4C116u, 0x1E376C08u, 0x2748774Cu, 0x34B0BCB5u, 0x391C0CB3u, 0x4ED8AA4Au, 0x5B9CCA4Fu, 0x682E6FF3u,
    0x748F82EEu, 0x78A5636Fu, 0x84C87814u, 0x8CC70208u, 0x90BEFFFAu, 0xA4506CEBu, 0xBEF9A3F7u, 0xC67178F2u
};

static inline uint32_t sha256_rotr(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static void sha256_compress(sioq_sha256_ctx_t *ctx, const uint8_t block[64]) {
    uint32_t w[64];
    for (uint32_t i = 0u; i < 16u; ++i) {
        w[i] = ((uint32_t)block[i * 4u + 0u] << 24u) |
               ((uint32_t)block[i * 4u + 1u] << 16u) |
               ((uint32_t)block[i * 4u + 2u] << 8u)  |
               ((uint32_t)block[i * 4u + 3u]);
    }
    for (uint32_t i = 16u; i < 64u; ++i) {
        uint32_t s0 = sha256_rotr(w[i - 15u], 7u) ^ sha256_rotr(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
        uint32_t s1 = sha256_rotr(w[i - 2u], 17u) ^ sha256_rotr(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
        w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }
    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];
    for (uint32_t i = 0u; i < 64u; ++i) {
        uint32_t S1 = sha256_rotr(e, 6u) ^ sha256_rotr(e, 11u) ^ sha256_rotr(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + k_sha256_k[i] + w[i];
        uint32_t S0 = sha256_rotr(a, 2u) ^ sha256_rotr(a, 13u) ^ sha256_rotr(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;
        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static void sha256_init(sioq_sha256_ctx_t *ctx) {
    ctx->state[0] = 0x6A09E667u; ctx->state[1] = 0xBB67AE85u;
    ctx->state[2] = 0x3C6EF372u; ctx->state[3] = 0xA54FF53Au;
    ctx->state[4] = 0x510E527Fu; ctx->state[5] = 0x9B05688Cu;
    ctx->state[6] = 0x1F83D9ABu; ctx->state[7] = 0x5BE0CD19u;
    ctx->bitlen = 0ULL;
    ctx->buflen = 0u;
}

static void sha256_update(sioq_sha256_ctx_t *ctx, const void *data, size_t len) {
    if (!data || len == 0u) return;
    const uint8_t *p = (const uint8_t *)data;
    ctx->bitlen += (uint64_t)len * 8ULL;
    if (ctx->buflen > 0u) {
        size_t take = 64u - ctx->buflen;
        if (take > len) take = len;
        memcpy(ctx->buf + ctx->buflen, p, take);
        ctx->buflen += take;
        p += take;
        len -= take;
        if (ctx->buflen == 64u) {
            sha256_compress(ctx, ctx->buf);
            ctx->buflen = 0u;
        }
    }
    while (len >= 64u) {
        sha256_compress(ctx, p);
        p += 64u;
        len -= 64u;
    }
    if (len > 0u) {
        memcpy(ctx->buf, p, len);
        ctx->buflen = len;
    }
}

static void sha256_final(sioq_sha256_ctx_t *ctx, uint8_t out_digest[32]) {
    ctx->buf[ctx->buflen++] = 0x80u;
    if (ctx->buflen > 56u) {
        memset(ctx->buf + ctx->buflen, 0, 64u - ctx->buflen);
        sha256_compress(ctx, ctx->buf);
        ctx->buflen = 0u;
    }
    memset(ctx->buf + ctx->buflen, 0, 56u - ctx->buflen);
    for (uint32_t i = 0u; i < 8u; ++i) {
        ctx->buf[56u + i] = (uint8_t)((ctx->bitlen >> (56u - i * 8u)) & 0xFFu);
    }
    sha256_compress(ctx, ctx->buf);
    for (uint32_t i = 0u; i < 8u; ++i) {
        out_digest[i * 4u + 0u] = (uint8_t)((ctx->state[i] >> 24u) & 0xFFu);
        out_digest[i * 4u + 1u] = (uint8_t)((ctx->state[i] >> 16u) & 0xFFu);
        out_digest[i * 4u + 2u] = (uint8_t)((ctx->state[i] >> 8u)  & 0xFFu);
        out_digest[i * 4u + 3u] = (uint8_t)((ctx->state[i])        & 0xFFu);
    }
}

static void sha256_u16_le(sioq_sha256_ctx_t *ctx, uint16_t v) {
    uint8_t b[2] = {(uint8_t)(v & 0xFFu), (uint8_t)((v >> 8u) & 0xFFu)};
    sha256_update(ctx, b, 2u);
}

static void sha256_u32_le(sioq_sha256_ctx_t *ctx, uint32_t v) {
    uint8_t b[4] = {
        (uint8_t)(v & 0xFFu), (uint8_t)((v >> 8u) & 0xFFu),
        (uint8_t)((v >> 16u) & 0xFFu), (uint8_t)((v >> 24u) & 0xFFu)
    };
    sha256_update(ctx, b, 4u);
}

static void sha256_u64_le(sioq_sha256_ctx_t *ctx, uint64_t v) {
    uint8_t b[8];
    for (uint32_t i = 0u; i < 8u; ++i) b[i] = (uint8_t)((v >> (i * 8u)) & 0xFFu);
    sha256_update(ctx, b, 8u);
}

void sioq_sha256(const void *data, size_t len, uint8_t out_digest[32]) {
    if (!out_digest) return;
    sioq_sha256_ctx_t ctx;
    sha256_init(&ctx);
    sha256_update(&ctx, data, len);
    sha256_final(&ctx, out_digest);
}

size_t sioq_ring128_group_bytes(sioq_rate_q4_t rate_q4) {
    switch (rate_q4) {
        case SIOQ_RATE_075:
        case SIOQ_RATE_100:
        case SIOQ_RATE_125:
        case SIOQ_RATE_150:
        case SIOQ_RATE_175:
        case SIOQ_RATE_200:
        case SIOQ_RATE_225:
        case SIOQ_RATE_250:
        case SIOQ_RATE_275:
        case SIOQ_RATE_300:
        case SIOQ_RATE_325:
        case SIOQ_RATE_350:
        case SIOQ_RATE_400:
        case SIOQ_RATE_500:
            return (size_t)rate_q4 * 128u;
        default:
            return 0u;
    }
}

/* =========================================================================
 * Internal I/O & Path Helpers
 * ========================================================================= */

static bool is_valid_profile(uint32_t p) {
    return p <= (uint32_t)SIOQ_PROFILE_P1_MIXED_V6;
}

static bool is_valid_layout_abi(uint32_t abi) {
    return abi <= (uint32_t)SIOQ_ABI_NV_SM89 || abi == (uint32_t)SIOQ_ABI_CANONICAL;
}

static bool is_valid_align(uint32_t align) {
    return align == 64u || align == 4096u || align == 16384u;
}

static bool is_aligned_to(uint64_t off, uint64_t align) {
    return align <= 1ULL ? true : ((off & (align - 1ULL)) == 0ULL);
}

static void default_tile_for_abi(sioq_layout_abi_t abi,
                                 uint16_t *tm, uint16_t *tn, uint16_t *tk) {
    switch (abi) {
        case SIOQ_ABI_APPLE_MSIMD: *tm = 8u;   *tn = 8u;   *tk = 32u; break;
        case SIOQ_ABI_NV_SM12X:    *tm = 16u;  *tn = 8u;   *tk = 64u; break;
        case SIOQ_ABI_AMD_GFX115X: *tm = 16u;  *tn = 16u;  *tk = 16u; break;
        case SIOQ_ABI_NV_SM8X:     *tm = 16u;  *tn = 8u;   *tk = 16u; break;
        case SIOQ_ABI_NV_SM70:     *tm = 8u;   *tn = 8u;   *tk = 4u;  break;
        case SIOQ_ABI_NV_SM100:    *tm = 128u; *tn = 128u; *tk = 64u; break;
        case SIOQ_ABI_NV_SM90:     *tm = 64u;  *tn = 64u;  *tk = 32u; break;
        case SIOQ_ABI_AMD_CDNA3:   *tm = 16u;  *tn = 16u;  *tk = 32u; break;
        case SIOQ_ABI_AMD_CDNA4:   *tm = 16u;  *tn = 16u;  *tk = 64u; break;
        case SIOQ_ABI_AMD_RDNA4:   *tm = 16u;  *tn = 16u;  *tk = 16u; break;
        case SIOQ_ABI_INTEL_XE2:   *tm = 8u;   *tn = 16u;  *tk = 32u; break;
        case SIOQ_ABI_NV_SM89:     *tm = 16u;  *tn = 8u;   *tk = 32u; break;
        case SIOQ_ABI_CANONICAL:   *tm = 1u;   *tn = 1u;   *tk = 128u; break;
        case SIOQ_ABI_DEFAULT:
        case SIOQ_ABI_APPLE_NAX:
        default:                   *tm = 8u;   *tn = 8u;   *tk = 64u; break;
    }
}

static sioq_status_t format_shard_path(const char *dir_path, uint32_t shard_idx,
                                       char *out_buf, size_t out_cap) {
    int n = snprintf(out_buf, out_cap, "%s/model-%05u.sioq", dir_path, shard_idx);
    if (n < 0 || (size_t)n >= out_cap) {
        return SIOQ_ERR_INVALID_ARG;
    }
    return SIOQ_OK;
}

static sioq_status_t write_all_at(int fd, uint64_t offset, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    /* macOS/Darwin pwrite() returns EINVAL for single transfers >= 2 GiB (INT_MAX).
     * Chunk transfers to 256 MiB so multi-GiB MoE banks write cleanly on macOS. */
    const size_t max_chunk = (size_t)256u << 20;
    size_t done = 0;
    while (done < len) {
        size_t rem = len - done;
        size_t step = (rem > max_chunk) ? max_chunk : rem;
        ssize_t n = pwrite(fd, p + done, step, (off_t)(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return SIOQ_ERR_IO;
        }
        if (n == 0) {
            return SIOQ_ERR_IO;
        }
        done += (size_t)n;
    }
    return SIOQ_OK;
}

static sioq_status_t write_zeros_at(int fd, uint64_t offset, uint64_t len) {
    static const uint8_t k_zeros[4096] = {0};
    uint64_t done = 0;
    while (done < len) {
        size_t chunk = (len - done > sizeof(k_zeros)) ? sizeof(k_zeros) : (size_t)(len - done);
        sioq_status_t st = write_all_at(fd, offset + done, k_zeros, chunk);
        if (st != SIOQ_OK) return st;
        done += chunk;
    }
    return SIOQ_OK;
}

/* =========================================================================
 * Multi-Shard Container Writer
 * ========================================================================= */

typedef struct {
    int      fd;
    uint64_t pos;
    uint64_t payload_bytes;
} sioq_writer_shard_t;

struct sioq_writer {
    char               *dir_path;
    sioq_profile_t      profile;
    uint16_t            version_major;
    uint32_t            extra_flags;
    sioq_layout_abi_t   layout_abi;
    uint32_t            payload_align_bytes;
    uint16_t            tile_m;
    uint16_t            tile_n;
    uint16_t            tile_k;
    uint16_t            abi_flags;
    uint8_t             source_sha256[32];
    uint8_t             weights_sha256[32];
    uint8_t             drafter_target_sha256[32];
    bool                has_kv_profile;
    sioq_kv_profile_t   kv_profile;
    uint64_t            max_shard_bytes;
    uint32_t            shard_count;
    sioq_writer_shard_t shards[SIOQ_MAX_SHARDS];
    sioq_tensor_desc_t *descs;
    uint32_t            tensor_count;
    uint32_t            tensor_cap;
    bool                finalized;
};

static uint64_t writer_payload_start(const sioq_writer_t *w) {
    return sioq_align_up((uint64_t)sizeof(sioq_file_header_t), (uint64_t)w->payload_align_bytes);
}

static sioq_status_t writer_open_next_shard(sioq_writer_t *w) {
    if (w->shard_count >= SIOQ_MAX_SHARDS) {
        return SIOQ_ERR_SHARD_LIMIT;
    }
    uint32_t idx = w->shard_count;
    char path[1024];
    sioq_status_t st = format_shard_path(w->dir_path, idx, path, sizeof(path));
    if (st != SIOQ_OK) return st;

    int fd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        return SIOQ_ERR_IO;
    }

    /* Reserve [0 .. payload_start) for header + page alignment padding */
    const uint64_t pstart = writer_payload_start(w);
    st = write_zeros_at(fd, 0ULL, pstart);
    if (st != SIOQ_OK) {
        close(fd);
        return st;
    }

    w->shards[idx].fd = fd;
    w->shards[idx].pos = pstart;
    w->shards[idx].payload_bytes = 0ULL;
    w->shard_count = idx + 1u;
    return SIOQ_OK;
}

sioq_status_t sioq_writer_open(const char *dir_path,
                               sioq_profile_t profile,
                               uint64_t max_shard_bytes,
                               sioq_writer_t **out_writer) {
    if (!dir_path || dir_path[0] == '\0' || !out_writer) {
        return SIOQ_ERR_INVALID_ARG;
    }
    *out_writer = NULL;

    if (!is_valid_profile((uint32_t)profile)) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (max_shard_bytes == 0ULL) {
        max_shard_bytes = SIOQ_DEFAULT_SHARD_CAP;
    }
    if (max_shard_bytes < 2ULL * SIOQ_PAGE_ALIGN) {
        return SIOQ_ERR_INVALID_ARG;
    }

    /* Create output directory if missing; verify it is a directory if existing */
    if (mkdir(dir_path, 0755) != 0) {
        if (errno != EEXIST) {
            return SIOQ_ERR_IO;
        }
        struct stat st_dir;
        if (stat(dir_path, &st_dir) != 0 || !S_ISDIR(st_dir.st_mode)) {
            return SIOQ_ERR_IO;
        }
    }

    sioq_writer_t *w = (sioq_writer_t *)calloc(1u, sizeof(sioq_writer_t));
    if (!w) {
        return SIOQ_ERR_OOM;
    }
    for (uint32_t i = 0; i < SIOQ_MAX_SHARDS; i++) {
        w->shards[i].fd = -1;
    }

    size_t dir_len = strlen(dir_path);
    w->dir_path = (char *)malloc(dir_len + 1u);
    if (!w->dir_path) {
        free(w);
        return SIOQ_ERR_OOM;
    }
    memcpy(w->dir_path, dir_path, dir_len + 1u);

    w->profile = profile;
    w->version_major = SIOQ_VERSION_MAJOR;
    w->extra_flags = 0u;
    w->layout_abi = SIOQ_ABI_DEFAULT;
    w->payload_align_bytes = sioq_abi_default_align(SIOQ_ABI_DEFAULT);
    default_tile_for_abi(SIOQ_ABI_DEFAULT, &w->tile_m, &w->tile_n, &w->tile_k);
    w->abi_flags = 0u;
    w->max_shard_bytes = max_shard_bytes;

    sioq_status_t st = writer_open_next_shard(w);
    if (st != SIOQ_OK) {
        sioq_writer_close(w);
        return st;
    }

    *out_writer = w;
    return SIOQ_OK;
}

sioq_status_t sioq_writer_set_flags(sioq_writer_t *w, uint32_t flags) {
    if (!w || w->finalized) {
        return SIOQ_ERR_INVALID_ARG;
    }
    w->extra_flags = flags;
    return SIOQ_OK;
}

sioq_status_t sioq_writer_set_source_sha256(sioq_writer_t *w, const uint8_t sha256[32]) {
    if (!w || w->finalized) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (sha256) {
        memcpy(w->source_sha256, sha256, 32u);
    } else {
        memset(w->source_sha256, 0, 32u);
    }
    return SIOQ_OK;
}

sioq_status_t sioq_writer_set_weights_sha256(sioq_writer_t *w, const uint8_t sha256[32]) {
    if (!w || w->finalized) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (sha256) {
        memcpy(w->weights_sha256, sha256, 32u);
    } else {
        memset(w->weights_sha256, 0, 32u);
    }
    return SIOQ_OK;
}

sioq_status_t sioq_writer_set_drafter_target_sha256(sioq_writer_t *w, const uint8_t sha256[32]) {
    if (!w || w->finalized) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (sha256) {
        memcpy(w->drafter_target_sha256, sha256, 32u);
    } else {
        memset(w->drafter_target_sha256, 0, 32u);
    }
    return SIOQ_OK;
}

sioq_status_t sioq_writer_set_kv_profile(sioq_writer_t *w, const sioq_kv_profile_t *profile) {
    if (!w || w->finalized) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (!profile) {
        w->has_kv_profile = false;
        memset(&w->kv_profile, 0, sizeof(w->kv_profile));
        return SIOQ_OK;
    }
    if (profile->global_k_fmt > (uint8_t)SIOQ_KV_FMT_Q4_G32 ||
        profile->global_v_fmt > (uint8_t)SIOQ_KV_FMT_Q4_G32 ||
        profile->swa_kv_fmt > (uint8_t)SIOQ_KV_FMT_Q4_G32) {
        return SIOQ_ERR_INVALID_ARG;
    }
    sioq_kv_profile_t p = *profile;
    p.profile_crc32c = sioq_kv_profile_compute_crc(&p);
    w->kv_profile = p;
    w->has_kv_profile = true;
    return SIOQ_OK;
}

sioq_status_t sioq_writer_set_version(sioq_writer_t *w, uint16_t version_major) {
    if (!w || w->finalized ||
        (version_major != SIOQ_VERSION_MAJOR_V5 &&
         version_major != SIOQ_VERSION_MAJOR_V6 &&
         version_major != SIOQ_VERSION_MAJOR_V7 &&
         version_major != SIOQ_VERSION_MAJOR_V8 &&
         version_major != SIOQ_VERSION_MAJOR_V9)) {
        return SIOQ_ERR_INVALID_ARG;
    }
    w->version_major = version_major;
    return SIOQ_OK;
}

sioq_status_t sioq_writer_set_layout_abi(sioq_writer_t *w,
                                         sioq_layout_abi_t layout_abi,
                                         uint32_t payload_align_bytes) {
    if (!w || w->finalized || w->tensor_count > 0u || !is_valid_layout_abi((uint32_t)layout_abi)) {
        return SIOQ_ERR_INVALID_ARG;
    }
    uint32_t align = (payload_align_bytes == 0u)
                         ? sioq_abi_default_align(layout_abi)
                         : payload_align_bytes;
    if (!is_valid_align(align)) {
        return SIOQ_ERR_INVALID_ARG;
    }
    w->layout_abi = layout_abi;
    w->payload_align_bytes = align;
    default_tile_for_abi(layout_abi, &w->tile_m, &w->tile_n, &w->tile_k);

    /* Adjust shard 0 initial reserved header padding to match new payload_start */
    if (w->shard_count == 1u && w->shards[0].fd >= 0) {
        const uint64_t pstart = writer_payload_start(w);
        if (ftruncate(w->shards[0].fd, (off_t)pstart) != 0) {
            return SIOQ_ERR_IO;
        }
        sioq_status_t st = write_zeros_at(w->shards[0].fd, 0ULL, pstart);
        if (st != SIOQ_OK) return st;
        w->shards[0].pos = pstart;
        w->shards[0].payload_bytes = 0ULL;
    }
    return SIOQ_OK;
}

sioq_status_t sioq_writer_set_tile_geometry(sioq_writer_t *w,
                                            uint16_t tile_m,
                                            uint16_t tile_n,
                                            uint16_t tile_k,
                                            uint16_t abi_flags) {
    if (!w || w->finalized) {
        return SIOQ_ERR_INVALID_ARG;
    }
    w->tile_m = tile_m;
    w->tile_n = tile_n;
    w->tile_k = tile_k;
    w->abi_flags = abi_flags;
    return SIOQ_OK;
}

static void compute_tensor_layout(uint64_t start_pos,
                                  uint64_t align_bytes,
                                  size_t data_bytes,
                                  size_t scale_bytes,
                                  size_t aux_bytes,
                                  uint64_t *out_data_off,
                                  uint64_t *out_scale_off,
                                  uint64_t *out_aux_off,
                                  uint64_t *out_end_pos) {
    uint64_t pos = start_pos;
    uint64_t d_off = 0ULL;
    uint64_t s_off = 0ULL;
    uint64_t a_off = 0ULL;

    if (data_bytes > 0u) {
        pos = sioq_align_up(pos, align_bytes);
        d_off = pos;
        pos += (uint64_t)data_bytes;
    }
    if (scale_bytes > 0u) {
        pos = sioq_align_up(pos, align_bytes);
        s_off = pos;
        pos += (uint64_t)scale_bytes;
    }
    if (aux_bytes > 0u) {
        pos = sioq_align_up(pos, align_bytes);
        a_off = pos;
        pos += (uint64_t)aux_bytes;
    }

    *out_data_off = d_off;
    *out_scale_off = s_off;
    *out_aux_off = a_off;
    *out_end_pos = pos;
}

sioq_status_t sioq_writer_add_tensor(sioq_writer_t *w,
                                     const sioq_tensor_desc_t *desc_template,
                                     const void *data, size_t data_bytes,
                                     const void *scales, size_t scale_bytes,
                                     const void *aux, size_t aux_bytes) {
    if (!w || w->finalized || !desc_template || desc_template->name[0] == '\0') {
        return SIOQ_ERR_INVALID_ARG;
    }
    if ((data_bytes > 0u && !data) ||
        (scale_bytes > 0u && !scales) ||
        (aux_bytes > 0u && !aux)) {
        return SIOQ_ERR_INVALID_ARG;
    }

    /* Fail closed on unassigned/removed tiers, act modes, codebooks, and scale modes */
    if (!sioq_tier_supported_by_version(desc_template->tier, w->version_major)) {
        return SIOQ_ERR_UNSUPPORTED;
    }
    if (!sioq_act_mode_is_valid(desc_template->act_mode)) {
        return SIOQ_ERR_UNSUPPORTED;
    }
    if (desc_template->act_mode == (uint32_t)SIOQ_ACT_I8_BLK128 &&
        (desc_template->cols == 0u || (desc_template->cols & 127u) != 0u)) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (!sioq_codebook_is_valid(desc_template->codebook)) {
        return SIOQ_ERR_UNSUPPORTED;
    }
    if (desc_template->tier == (uint32_t)SIOQ_TIER_TRELLIS_I8 &&
        !sioq_codebook_is_trellis(desc_template->codebook)) {
        return SIOQ_ERR_UNSUPPORTED;
    }
    if (desc_template->tier == (uint32_t)SIOQ_TIER_SLAB_TRELLIS_I8) {
        if (desc_template->rows == 0u || desc_template->cols == 0u ||
            (desc_template->rows & 127u) != 0u || (desc_template->cols & 127u) != 0u ||
            (desc_template->state_bits != 12u && desc_template->state_bits != 16u)) {
            return SIOQ_ERR_INVALID_ARG;
        }
        if (desc_template->scale_mode != (uint32_t)SIOQ_SCALE_TILE128_FP16 &&
            desc_template->scale_mode != (uint32_t)SIOQ_SCALE_TRELLIS_G128_F16 &&
            desc_template->scale_mode != (uint32_t)SIOQ_SCALE_TRELLIS_ROW_U4_G128) {
            return SIOQ_ERR_UNSUPPORTED;
        }
        const uint32_t num_slabs = desc_template->rows >> 7u;
        const uint64_t need_aux = (uint64_t)num_slabs * (uint64_t)sizeof(sioq_slab_desc_t);
        if (!aux || (uint64_t)aux_bytes != need_aux) {
            return SIOQ_ERR_INVALID_ARG;
        }
        sioq_status_t vst = sioq_slab_trellis_validate(
            (const sioq_slab_desc_t *)aux, num_slabs,
            desc_template->rows, desc_template->cols, (uint64_t)data_bytes);
        if (vst != SIOQ_OK) return vst;
    }
    if (!sioq_scale_mode_is_valid(desc_template->scale_mode)) {
        return SIOQ_ERR_UNSUPPORTED;
    }
    if ((desc_template->tier == (uint32_t)SIOQ_TIER_HI8 ||
         desc_template->tier == (uint32_t)SIOQ_TIER_HI6 ||
         desc_template->tier == (uint32_t)SIOQ_TIER_HI4 ||
         desc_template->tier == (uint32_t)SIOQ_TIER_HSQ4 ||
         desc_template->tier == (uint32_t)SIOQ_TIER_PRQ_I8) &&
        desc_template->cols > SIOQ_INT8_K_MAX) {
        return SIOQ_ERR_OVERFLOW;
    }

    /* Grow descriptor table upfront before mutating shard files */
    if (w->tensor_count == w->tensor_cap) {
        uint32_t new_cap = (w->tensor_cap == 0u) ? 64u : (w->tensor_cap * 2u);
        sioq_tensor_desc_t *new_descs = (sioq_tensor_desc_t *)realloc(
            w->descs, (size_t)new_cap * sizeof(sioq_tensor_desc_t));
        if (!new_descs) {
            return SIOQ_ERR_OOM;
        }
        w->descs = new_descs;
        w->tensor_cap = new_cap;
    }

    uint32_t cur = w->shard_count - 1u;
    const uint64_t align_b = (uint64_t)w->payload_align_bytes;
    const uint64_t pstart = writer_payload_start(w);
    uint64_t data_off = 0ULL, scale_off = 0ULL, aux_off = 0ULL, end_pos = 0ULL;
    compute_tensor_layout(w->shards[cur].pos, align_b, data_bytes, scale_bytes, aux_bytes,
                          &data_off, &scale_off, &aux_off, &end_pos);

    /* Roll over to a new shard if current shard already holds data and this tensor exceeds cap */
    if (w->shards[cur].pos > pstart && end_pos > w->max_shard_bytes) {
        sioq_status_t st = writer_open_next_shard(w);
        if (st != SIOQ_OK) return st;
        cur = w->shard_count - 1u;
        compute_tensor_layout(w->shards[cur].pos, align_b, data_bytes, scale_bytes, aux_bytes,
                              &data_off, &scale_off, &aux_off, &end_pos);
    }

    int fd = w->shards[cur].fd;
    uint64_t write_pos = w->shards[cur].pos;
    uint32_t crc = 0u;
    sioq_status_t st = SIOQ_OK;

    if (data_bytes > 0u) {
        if (data_off > write_pos) {
            st = write_zeros_at(fd, write_pos, data_off - write_pos);
            if (st != SIOQ_OK) return st;
        }
        st = write_all_at(fd, data_off, data, data_bytes);
        if (st != SIOQ_OK) return st;
        crc = sioq_crc32c(data, data_bytes, crc);
        write_pos = data_off + (uint64_t)data_bytes;
    }

    if (scale_bytes > 0u) {
        if (scale_off > write_pos) {
            st = write_zeros_at(fd, write_pos, scale_off - write_pos);
            if (st != SIOQ_OK) return st;
        }
        st = write_all_at(fd, scale_off, scales, scale_bytes);
        if (st != SIOQ_OK) return st;
        crc = sioq_crc32c(scales, scale_bytes, crc);
        write_pos = scale_off + (uint64_t)scale_bytes;
    }

    if (aux_bytes > 0u) {
        if (aux_off > write_pos) {
            st = write_zeros_at(fd, write_pos, aux_off - write_pos);
            if (st != SIOQ_OK) return st;
        }
        st = write_all_at(fd, aux_off, aux, aux_bytes);
        if (st != SIOQ_OK) return st;
        crc = sioq_crc32c(aux, aux_bytes, crc);
        write_pos = aux_off + (uint64_t)aux_bytes;
    }

    sioq_tensor_desc_t desc = *desc_template;
    desc.name[SIOQ_MAX_NAME_LEN - 1u] = '\0';
    desc.shard_index = cur;
    desc.data_offset = data_off;
    desc.data_bytes = (uint64_t)data_bytes;
    desc.scale_offset = scale_off;
    desc.scale_bytes = (uint64_t)scale_bytes;
    desc.aux_offset = aux_off;
    desc.aux_bytes = (uint64_t)aux_bytes;
    desc.payload_crc32 = crc;
    /* Preserve reserved[0] (tensor_flags) and v6.3 reserved[1..7] (rot_in/out_log2, u8_code_id, cb_unit).
     * For SIOQ_TIER_AUX_BLOB (v0.8.0/v0.9.1), also preserve reserved[8..11] (aux_subtype, aux_version, aux_flags, ple_enc). */
    uint8_t keep_meta[12];
    const size_t keep_len = (desc.tier == (uint32_t)SIOQ_TIER_AUX_BLOB) ? 12u : 8u;
    memcpy(keep_meta, desc.reserved, keep_len);
    memset(desc.reserved, 0, sizeof(desc.reserved));
    memcpy(desc.reserved, keep_meta, keep_len);

    w->descs[w->tensor_count++] = desc;
    w->shards[cur].pos = write_pos;
    w->shards[cur].payload_bytes = write_pos - pstart;
    return SIOQ_OK;
}

sioq_status_t sioq_writer_finalize(sioq_writer_t *w) {
    if (!w || w->finalized) {
        return SIOQ_ERR_INVALID_ARG;
    }

    /* Append 64-byte-aligned tensor descriptor table to the end of shard 0 */
    uint64_t table_offset = sioq_align_up(w->shards[0].pos, 64ULL);
    if (table_offset > w->shards[0].pos) {
        sioq_status_t st = write_zeros_at(w->shards[0].fd, w->shards[0].pos,
                                          table_offset - w->shards[0].pos);
        if (st != SIOQ_OK) return st;
    }
    if (w->tensor_count > 0u) {
        size_t table_bytes = (size_t)w->tensor_count * sizeof(sioq_tensor_desc_t);
        sioq_status_t st = write_all_at(w->shards[0].fd, table_offset, w->descs, table_bytes);
        if (st != SIOQ_OK) return st;
    }

    uint32_t flags = w->extra_flags;
    if (w->profile == SIOQ_PROFILE_P3_INT8_EXACT) {
        flags |= (SIOQ_HDR_FLAG_ZERO_ULP | SIOQ_HDR_FLAG_K64_ASC);
    } else if (w->profile == SIOQ_PROFILE_P1_MIXED_V6) {
        flags |= SIOQ_HDR_FLAG_PER_EXPERT_TIER;
    }
    if (w->has_kv_profile) {
        flags |= SIOQ_HDR_FLAG_HAS_KV_PROFILE;
    }
    if (w->layout_abi == SIOQ_ABI_CANONICAL) {
        flags |= SIOQ_HDR_FLAG_CANONICAL;
    }
    {
        uint8_t wsha_acc = 0u;
        for (size_t i = 0u; i < 32u; ++i) wsha_acc |= w->weights_sha256[i];
        if (wsha_acc != 0u) {
            flags |= SIOQ_HDR_FLAG_WEIGHTS_SHA256;
        }
    }
    for (uint32_t i = 0u; i < w->tensor_count; ++i) {
        if (w->descs[i].tier == (uint32_t)SIOQ_TIER_AUX_BLOB) {
            if (sioq_desc_aux_is_required(&w->descs[i])) {
                flags |= SIOQ_HDR_FLAG_HAS_AUX_REQUIRED;
            } else {
                flags |= SIOQ_HDR_FLAG_HAS_AUX_OPTIONAL;
            }
        }
    }
    const uint64_t hdr_magic = (w->version_major == SIOQ_VERSION_MAJOR_V5)
                                   ? SIOQ_MAGIC_V5
                                   : SIOQ_MAGIC_V6;

    const uint64_t pstart = writer_payload_start(w);
    /* Finalize header (with header_crc32) at offset 0 of every shard */
    for (uint32_t s = 0; s < w->shard_count; s++) {
        sioq_file_header_t hdr;
        memset(&hdr, 0, sizeof(hdr));
        hdr.magic = hdr_magic;
        hdr.version_major = w->version_major;
        hdr.version_minor = (w->version_major == SIOQ_VERSION_MAJOR_V6) ? 3u : SIOQ_VERSION_MINOR;
        hdr.header_bytes = (uint32_t)sizeof(sioq_file_header_t);
        hdr.profile = (uint32_t)w->profile;
        hdr.shard_index = s;
        hdr.shard_count = w->shard_count;
        hdr.tensor_count = (s == 0u) ? w->tensor_count : 0u;
        hdr.max_shard_bytes = w->max_shard_bytes;
        hdr.tensor_table_offset = (s == 0u) ? table_offset : 0ULL;
        hdr.payload_offset = pstart;
        hdr.payload_bytes = w->shards[s].payload_bytes;
        hdr.flags = flags;
        memcpy(hdr.source_sha256, w->source_sha256, 32u);
        memcpy(hdr.weights_sha256, w->weights_sha256, 32u);
        memcpy(hdr.drafter_target_sha256, w->drafter_target_sha256, 32u);
        hdr.layout_abi = (uint32_t)w->layout_abi;
        hdr.payload_align_bytes = w->payload_align_bytes;
        hdr.tile_m = w->tile_m;
        hdr.tile_n = w->tile_n;
        hdr.tile_k = w->tile_k;
        hdr.abi_flags = w->abi_flags;
        if (w->has_kv_profile) {
            memcpy(hdr.reserved, &w->kv_profile, sizeof(sioq_kv_profile_t));
            /* reserved[16..71] (56 B) remain zero-filled from memset above */
        }
        hdr.header_crc32 = 0u;
        hdr.header_crc32 = sioq_crc32c(&hdr, sizeof(hdr), 0u);

        sioq_status_t st = write_all_at(w->shards[s].fd, 0ULL, &hdr, sizeof(hdr));
        if (st != SIOQ_OK) return st;
    }

    w->finalized = true;
    return SIOQ_OK;
}

void sioq_writer_close(sioq_writer_t *w) {
    if (!w) return;
    for (uint32_t s = 0; s < w->shard_count; s++) {
        if (w->shards[s].fd >= 0) {
            close(w->shards[s].fd);
            w->shards[s].fd = -1;
        }
    }
    free(w->descs);
    free(w->dir_path);
    free(w);
}

/* =========================================================================
 * Zero-Copy mmap Multi-Shard Reader
 * ========================================================================= */

typedef struct {
    void    *base;
    uint64_t size;
} sioq_reader_shard_t;

struct sioq_reader {
    sioq_profile_t            profile;
    uint16_t                  version_major;
    uint16_t                  version_minor;
    uint32_t                  flags;
    sioq_layout_abi_t         layout_abi;
    uint32_t                  payload_align_bytes;
    uint16_t                  tile_m;
    uint16_t                  tile_n;
    uint16_t                  tile_k;
    uint16_t                  abi_flags;
    uint8_t                   source_sha256[32];
    uint8_t                   weights_sha256[32];
    uint8_t                   drafter_target_sha256[32];
    bool                      has_kv_profile;
    sioq_kv_profile_t         kv_profile;
    uint32_t                  shard_count;
    uint32_t                  tensor_count;
    sioq_reader_shard_t       shards[SIOQ_MAX_SHARDS];
    const sioq_tensor_desc_t *descs; /* zero-copy pointer into shard 0 mmap */
};

static uint32_t header_effective_align(const sioq_file_header_t *hdr) {
    if (hdr->payload_align_bytes != 0u) {
        return hdr->payload_align_bytes;
    }
    return sioq_abi_default_align((sioq_layout_abi_t)hdr->layout_abi);
}

static sioq_status_t validate_shard_header(const void *base,
                                           uint64_t file_size,
                                           uint32_t expected_idx,
                                           sioq_file_header_t *out_hdr) {
    if (file_size < sizeof(sioq_file_header_t)) {
        return SIOQ_ERR_BAD_MAGIC;
    }
    sioq_file_header_t hdr;
    memcpy(&hdr, base, sizeof(hdr));

    const bool is_v5 = (hdr.magic == SIOQ_MAGIC_V5 && hdr.version_major == SIOQ_VERSION_MAJOR_V5);
    const bool is_v6 = (hdr.magic == SIOQ_MAGIC_V6 && hdr.version_major == SIOQ_VERSION_MAJOR_V6);
    const bool is_v7 = (hdr.magic == SIOQ_MAGIC_V7 && hdr.version_major == SIOQ_VERSION_MAJOR_V7);
    const bool is_v8 = (hdr.magic == SIOQ_MAGIC_V8 && hdr.version_major == SIOQ_VERSION_MAJOR_V8);
    const bool is_v9 = (hdr.magic == SIOQ_MAGIC_V9 && hdr.version_major == SIOQ_VERSION_MAJOR_V9);
    if ((!is_v5 && !is_v6 && !is_v7 && !is_v8 && !is_v9) ||
        hdr.header_bytes != (uint32_t)sizeof(sioq_file_header_t)) {
        return SIOQ_ERR_BAD_MAGIC;
    }

    uint32_t stored_crc = hdr.header_crc32;
    hdr.header_crc32 = 0u;
    uint32_t calc_crc = sioq_crc32c(&hdr, sizeof(hdr), 0u);
    if (calc_crc != stored_crc) {
        return SIOQ_ERR_BAD_CRC;
    }
    hdr.header_crc32 = stored_crc;

    if ((hdr.flags & SIOQ_HDR_FLAG_HAS_KV_PROFILE) != 0u) {
        sioq_kv_profile_t kvp;
        memcpy(&kvp, hdr.reserved, sizeof(kvp));
        if (!sioq_kv_profile_validate(&kvp)) {
            return SIOQ_ERR_BAD_CRC;
        }
    }

    if (!is_valid_profile(hdr.profile) ||
        !is_valid_layout_abi(hdr.layout_abi) ||
        hdr.shard_index != expected_idx ||
        hdr.shard_count == 0u ||
        hdr.shard_count > SIOQ_MAX_SHARDS) {
        return SIOQ_ERR_INVALID_ARG;
    }

    uint32_t eff_align = header_effective_align(&hdr);
    if (!is_valid_align(eff_align) ||
        !is_aligned_to(hdr.payload_offset, (uint64_t)eff_align) ||
        hdr.payload_offset < sizeof(sioq_file_header_t) ||
        hdr.payload_offset > file_size ||
        hdr.payload_bytes > file_size - hdr.payload_offset) {
        return SIOQ_ERR_INVALID_ARG;
    }

    *out_hdr = hdr;
    return SIOQ_OK;
}

static sioq_status_t map_shard_file(const char *dir_path,
                                    uint32_t shard_idx,
                                    sioq_reader_shard_t *out_shard) {
    char path[1024];
    sioq_status_t st = format_shard_path(dir_path, shard_idx, path, sizeof(path));
    if (st != SIOQ_OK) return st;

    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        return SIOQ_ERR_IO;
    }
    struct stat sb;
    if (fstat(fd, &sb) != 0) {
        close(fd);
        return SIOQ_ERR_IO;
    }
    if (sb.st_size < (off_t)sizeof(sioq_file_header_t)) {
        close(fd);
        return SIOQ_ERR_BAD_MAGIC;
    }

    uint64_t fsize = (uint64_t)sb.st_size;
    void *base = mmap(NULL, (size_t)fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (base == MAP_FAILED) {
        return SIOQ_ERR_IO;
    }

    out_shard->base = base;
    out_shard->size = fsize;
    return SIOQ_OK;
}

static sioq_status_t validate_range(uint64_t offset, uint64_t bytes, uint64_t shard_size, uint64_t align_bytes) {
    if (bytes == 0ULL) {
        return SIOQ_OK;
    }
    if (!is_aligned_to(offset, align_bytes) || offset > shard_size || bytes > shard_size - offset) {
        return SIOQ_ERR_INVALID_ARG;
    }
    return SIOQ_OK;
}

sioq_status_t sioq_reader_open(const char *dir_path, sioq_reader_t **out_reader) {
    return sioq_reader_open_ex(dir_path, SIOQ_VERSION_MAJOR_V9, SIOQ_AUX_KNOWN_MASK_V097, out_reader);
}

sioq_status_t sioq_reader_open_ex(const char *dir_path,
                                  uint16_t max_version_major,
                                  uint32_t known_aux_subtype_mask,
                                  sioq_reader_t **out_reader) {
    if (!dir_path || dir_path[0] == '\0' || !out_reader) {
        return SIOQ_ERR_INVALID_ARG;
    }
    *out_reader = NULL;
    const uint16_t eff_max_major = (max_version_major == 0u) ? SIOQ_VERSION_MAJOR : max_version_major;

    sioq_reader_t *r = (sioq_reader_t *)calloc(1u, sizeof(sioq_reader_t));
    if (!r) {
        return SIOQ_ERR_OOM;
    }

    /* Map and validate shard 0 */
    sioq_status_t st = map_shard_file(dir_path, 0u, &r->shards[0]);
    if (st != SIOQ_OK) {
        sioq_reader_close(r);
        return st;
    }
    r->shard_count = 1u;

    sioq_file_header_t hdr0;
    st = validate_shard_header(r->shards[0].base, r->shards[0].size, 0u, &hdr0);
    if (st != SIOQ_OK) {
        sioq_reader_close(r);
        return st;
    }
    if (hdr0.version_major > eff_max_major) {
        sioq_reader_close(r);
        return SIOQ_ERR_UNSUPPORTED;
    }
    if ((hdr0.abi_flags & (uint16_t)(~SIOQ_ABI_FLAGS_KNOWN_MASK)) != 0u) {
        sioq_reader_close(r);
        return SIOQ_ERR_UNSUPPORTED;
    }
    if (eff_max_major <= SIOQ_VERSION_MAJOR_V8) {
        if (hdr0.layout_abi > (uint32_t)SIOQ_ABI_NV_SM100 ||
            (hdr0.flags & SIOQ_HDR_FLAG_CANONICAL) != 0u) {
            sioq_reader_close(r);
            return SIOQ_ERR_UNSUPPORTED;
        }
    }

    /* Validate tensor table bounds inside shard 0 */
    uint64_t table_bytes = (uint64_t)hdr0.tensor_count * (uint64_t)sizeof(sioq_tensor_desc_t);
    if (hdr0.tensor_table_offset > r->shards[0].size ||
        table_bytes > r->shards[0].size - hdr0.tensor_table_offset) {
        sioq_reader_close(r);
        return SIOQ_ERR_INVALID_ARG;
    }

    r->profile = (sioq_profile_t)hdr0.profile;
    r->version_major = hdr0.version_major;
    r->version_minor = hdr0.version_minor;
    r->flags = hdr0.flags;
    r->layout_abi = (sioq_layout_abi_t)hdr0.layout_abi;
    r->payload_align_bytes = header_effective_align(&hdr0);
    r->tile_m = hdr0.tile_m;
    r->tile_n = hdr0.tile_n;
    r->tile_k = hdr0.tile_k;
    r->abi_flags = hdr0.abi_flags;
    memcpy(r->source_sha256, hdr0.source_sha256, 32u);
    memcpy(r->weights_sha256, hdr0.weights_sha256, 32u);
    memcpy(r->drafter_target_sha256, hdr0.drafter_target_sha256, 32u);
    if ((hdr0.flags & SIOQ_HDR_FLAG_HAS_KV_PROFILE) != 0u) {
        memcpy(&r->kv_profile, hdr0.reserved, sizeof(r->kv_profile));
        r->has_kv_profile = true;
    }
    r->tensor_count = hdr0.tensor_count;
    if (hdr0.tensor_count > 0u) {
        r->descs = (const sioq_tensor_desc_t *)((const uint8_t *)r->shards[0].base +
                                                hdr0.tensor_table_offset);
    }

    /* Map and validate remaining shards 1 .. shard_count - 1 */
    for (uint32_t s = 1u; s < hdr0.shard_count; s++) {
        st = map_shard_file(dir_path, s, &r->shards[s]);
        if (st != SIOQ_OK) {
            sioq_reader_close(r);
            return st;
        }
        r->shard_count = s + 1u;

        sioq_file_header_t hdrs;
        st = validate_shard_header(r->shards[s].base, r->shards[s].size, s, &hdrs);
        if (st != SIOQ_OK) {
            sioq_reader_close(r);
            return st;
        }
        if (hdrs.shard_count != hdr0.shard_count ||
            hdrs.profile != hdr0.profile ||
            hdrs.version_major != hdr0.version_major ||
            hdrs.flags != hdr0.flags ||
            hdrs.layout_abi != hdr0.layout_abi ||
            header_effective_align(&hdrs) != r->payload_align_bytes ||
            memcmp(hdrs.source_sha256, hdr0.source_sha256, 32u) != 0 ||
            memcmp(hdrs.weights_sha256, hdr0.weights_sha256, 32u) != 0 ||
            memcmp(hdrs.drafter_target_sha256, hdr0.drafter_target_sha256, 32u) != 0 ||
            ((hdr0.flags & SIOQ_HDR_FLAG_HAS_KV_PROFILE) != 0u &&
             memcmp(hdrs.reserved, hdr0.reserved, sizeof(sioq_kv_profile_t)) != 0)) {
            sioq_reader_close(r);
            return SIOQ_ERR_INVALID_ARG;
        }
    }

    /* Validate every tensor descriptor's tier support, shard index, alignment, bounds, and guards */
    for (uint32_t i = 0; i < r->tensor_count; i++) {
        sioq_tensor_desc_t d = r->descs[i];
        if (!sioq_tier_supported_by_version(d.tier, eff_max_major) ||
            (hdr0.version_major <= SIOQ_VERSION_MAJOR_V7 && d.tier > SIOQ_TIER_MAX_V7)) {
            sioq_reader_close(r);
            return SIOQ_ERR_UNSUPPORTED;
        }
        if (!sioq_act_mode_is_valid(d.act_mode) ||
            !sioq_codebook_is_valid(d.codebook) ||
            !sioq_scale_mode_is_valid(d.scale_mode)) {
            sioq_reader_close(r);
            return SIOQ_ERR_UNSUPPORTED;
        }
        if (d.act_mode == (uint32_t)SIOQ_ACT_I8_BLK128 &&
            (d.cols == 0u || (d.cols & 127u) != 0u)) {
            sioq_reader_close(r);
            return SIOQ_ERR_INVALID_ARG;
        }
        if (d.tier == (uint32_t)SIOQ_TIER_TRELLIS_I8 &&
            !sioq_codebook_is_trellis(d.codebook)) {
            sioq_reader_close(r);
            return SIOQ_ERR_UNSUPPORTED;
        }
        if ((d.tier == (uint32_t)SIOQ_TIER_TRELLIS_I8 ||
             d.tier == (uint32_t)SIOQ_TIER_SLAB_TRELLIS_I8) &&
            (d.scale_mode == (uint32_t)SIOQ_SCALE_TRELLIS_G128_F16 ||
             d.scale_mode == (uint32_t)SIOQ_SCALE_TRELLIS_ROW_U4_G128)) {
            if (d.rows == 0u || d.cols == 0u || (d.cols & 127u) != 0u) {
                sioq_reader_close(r);
                return SIOQ_ERR_INVALID_ARG;
            }
            const uint64_t nb = (uint64_t)(d.cols >> 7u);
            uint64_t need_sc = 0ULL;
            if (d.scale_mode == (uint32_t)SIOQ_SCALE_TRELLIS_G128_F16) {
                uint64_t tmp = 0ULL;
                if (!sioq_mul_u64_checked((uint64_t)d.rows, nb, &tmp) ||
                    !sioq_mul_u64_checked(tmp, 2ULL, &need_sc)) {
                    sioq_reader_close(r);
                    return SIOQ_ERR_OVERFLOW;
                }
            } else {
                uint64_t sup_b = 0ULL, sub_b = 0ULL;
                if (!sioq_mul_u64_checked((uint64_t)d.rows, 2ULL, &sup_b) ||
                    !sioq_mul_u64_checked((uint64_t)d.rows, (nb + 1ULL) >> 1u, &sub_b) ||
                    sup_b > (~0ULL) - sub_b) {
                    sioq_reader_close(r);
                    return SIOQ_ERR_OVERFLOW;
                }
                need_sc = sup_b + sub_b;
            }
            if (d.scale_bytes < need_sc) {
                sioq_reader_close(r);
                return SIOQ_ERR_INVALID_ARG;
            }
        }
        if (d.tier == (uint32_t)SIOQ_TIER_SLAB_TRELLIS_I8) {
            if (d.rows == 0u || d.cols == 0u || (d.rows & 127u) != 0u || (d.cols & 127u) != 0u ||
                (d.state_bits != 12u && d.state_bits != 16u)) {
                sioq_reader_close(r);
                return SIOQ_ERR_INVALID_ARG;
            }
            if (d.scale_mode == (uint32_t)SIOQ_SCALE_TILE128_FP16) {
                uint64_t tiles = 0ULL, need_sc = 0ULL;
                if (!sioq_mul_u64_checked((uint64_t)(d.rows >> 7u), (uint64_t)(d.cols >> 7u), &tiles) ||
                    !sioq_mul_u64_checked(tiles, 2ULL, &need_sc)) {
                    sioq_reader_close(r);
                    return SIOQ_ERR_OVERFLOW;
                }
                if (d.scale_bytes < need_sc) {
                    sioq_reader_close(r);
                    return SIOQ_ERR_INVALID_ARG;
                }
            } else if (d.scale_mode != (uint32_t)SIOQ_SCALE_TRELLIS_G128_F16 &&
                       d.scale_mode != (uint32_t)SIOQ_SCALE_TRELLIS_ROW_U4_G128) {
                sioq_reader_close(r);
                return SIOQ_ERR_UNSUPPORTED;
            }
        }
        if (eff_max_major <= SIOQ_VERSION_MAJOR_V8 &&
            (d.act_mode == (uint32_t)SIOQ_ACT_I8_BLK128 ||
             sioq_codebook_is_trellis(d.codebook) ||
             d.scale_mode == (uint32_t)SIOQ_SCALE_HI4_ROW_U4 ||
             d.scale_mode == (uint32_t)SIOQ_SCALE_HSQ4_ROW_U2_G8 ||
             d.scale_mode == (uint32_t)SIOQ_SCALE_HSQ4_ROW_U4_G16 ||
             d.scale_mode == (uint32_t)SIOQ_SCALE_L0_TOP3_EXP ||
             d.scale_mode == (uint32_t)SIOQ_SCALE_TRELLIS_G128_F16 ||
             d.scale_mode == (uint32_t)SIOQ_SCALE_TRELLIS_ROW_U4_G128)) {
            sioq_reader_close(r);
            return SIOQ_ERR_UNSUPPORTED;
        }
        if (d.shard_index >= r->shard_count) {
            sioq_reader_close(r);
            return SIOQ_ERR_INVALID_ARG;
        }
        /* SIOQ v6.2: validate zero-copy FP4Head (E2M1 + f16-g32 + optional err_l2) */
        if (d.tier == (uint32_t)SIOQ_TIER_FP4_HEAD) {
            if (d.rows == 0u || d.cols == 0u || (d.cols & 31u) != 0u) {
                sioq_reader_close(r);
                return SIOQ_ERR_INVALID_ARG;
            }
            const uint64_t need_codes = (uint64_t)d.rows * (uint64_t)(d.cols >> 1u);
            const uint64_t need_scales = (uint64_t)d.rows * (uint64_t)(d.cols >> 5u) * 2ULL;
            if (d.data_bytes < need_codes || d.scale_bytes < need_scales ||
                (d.aux_bytes != 0ULL && d.aux_bytes < (uint64_t)d.rows * 4ULL)) {
                sioq_reader_close(r);
                return SIOQ_ERR_INVALID_ARG;
            }
        }
        /* SIOQ v6.2 / v0.9.0 / v0.9.6: validate zero-copy HI8 / A8 prefill (W_i8 + exact per-mode scales) */
        if (d.tier == (uint32_t)SIOQ_TIER_HI8) {
            if (d.rows == 0u || d.cols == 0u) {
                sioq_reader_close(r);
                return SIOQ_ERR_INVALID_ARG;
            }
            if (d.cols > SIOQ_INT8_K_MAX) {
                sioq_reader_close(r);
                return SIOQ_ERR_OVERFLOW;
            }
            uint64_t need_codes = 0ULL;
            if (!sioq_mul_u64_checked((uint64_t)d.rows, (uint64_t)d.cols, &need_codes)) {
                sioq_reader_close(r);
                return SIOQ_ERR_OVERFLOW;
            }
            uint64_t need_scales = 0ULL;
            if (d.scale_mode == (uint32_t)SIOQ_SCALE_HI_ROW_F16) {
                if ((d.cols & 127u) != 0u) {
                    sioq_reader_close(r);
                    return SIOQ_ERR_INVALID_ARG;
                }
                if (!sioq_mul_u64_checked((uint64_t)d.rows, 2ULL, &need_scales)) {
                    sioq_reader_close(r);
                    return SIOQ_ERR_OVERFLOW;
                }
            } else if (d.scale_mode == (uint32_t)SIOQ_SCALE_HI_G128_F16) {
                if ((d.cols & 127u) != 0u) {
                    sioq_reader_close(r);
                    return SIOQ_ERR_INVALID_ARG;
                }
                uint64_t blocks = 0ULL;
                if (!sioq_mul_u64_checked((uint64_t)d.rows, (uint64_t)(d.cols >> 7u), &blocks) ||
                    !sioq_mul_u64_checked(blocks, 2ULL, &need_scales)) {
                    sioq_reader_close(r);
                    return SIOQ_ERR_OVERFLOW;
                }
            } else if (d.scale_mode == (uint32_t)SIOQ_SCALE_G32_FP16_A8) {
                if ((d.cols & 31u) != 0u) {
                    sioq_reader_close(r);
                    return SIOQ_ERR_INVALID_ARG;
                }
                uint64_t row_f32 = 0ULL;
                uint64_t blk_f16 = 0ULL;
                uint64_t blks = 0ULL;
                if (!sioq_mul_u64_checked((uint64_t)d.rows, 4ULL, &row_f32) ||
                    !sioq_mul_u64_checked((uint64_t)d.rows, (uint64_t)(d.cols >> 5u), &blks) ||
                    !sioq_mul_u64_checked(blks, 2ULL, &blk_f16)) {
                    sioq_reader_close(r);
                    return SIOQ_ERR_OVERFLOW;
                }
                need_scales = (row_f32 < blk_f16) ? row_f32 : blk_f16;
            } else {
                sioq_reader_close(r);
                return SIOQ_ERR_UNSUPPORTED;
            }
            if (d.data_bytes < need_codes || d.scale_bytes < need_scales) {
                sioq_reader_close(r);
                return SIOQ_ERR_INVALID_ARG;
            }
        }
        /* SIOQ v0.7.0 / v0.9.4: validate OCP 6-bit FP6 E2M3 & E3M2 + per-32 UE8M0 scales (6.25 bpw) */
        if (d.tier == (uint32_t)SIOQ_TIER_FP6_E2M3 || d.tier == (uint32_t)SIOQ_TIER_FP6_E3M2) {
            if (d.rows == 0u || d.cols == 0u || (d.cols & 31u) != 0u) {
                sioq_reader_close(r);
                return SIOQ_ERR_INVALID_ARG;
            }
            const uint64_t need_codes = (uint64_t)d.rows * (uint64_t)(d.cols >> 2u) * 3ULL;
            const uint64_t need_scales = (uint64_t)d.rows * (uint64_t)(d.cols >> 5u);
            if (d.data_bytes < need_codes || d.scale_bytes < need_scales) {
                sioq_reader_close(r);
                return SIOQ_ERR_INVALID_ARG;
            }
        }
        /* SIOQ v0.9.4: validate 8-bit affine g64 (8.50 bpw: 1B/w + per-64 (scale,bias) pairs) */
        if (d.tier == (uint32_t)SIOQ_TIER_AFFINE_Q8_G64) {
            if (d.rows == 0u || d.cols == 0u || (d.cols & 63u) != 0u) {
                sioq_reader_close(r);
                return SIOQ_ERR_INVALID_ARG;
            }
            const uint64_t need_codes = (uint64_t)d.rows * (uint64_t)d.cols;
            const uint64_t n_groups = (uint64_t)d.rows * (uint64_t)(d.cols >> 6u);
            const bool split_sb = (d.aux_bytes >= n_groups * 2ULL && d.scale_bytes >= n_groups * 2ULL);
            const bool packed_sb = (d.scale_bytes >= n_groups * 4ULL);
            if (d.data_bytes < need_codes || (!packed_sb && !split_sb)) {
                sioq_reader_close(r);
                return SIOQ_ERR_INVALID_ARG;
            }
        }
        /* SIOQ v0.7.0: validate 4-bit affine g64 (4.50 bpw: nibbles + per-64 (scale,bias) pairs) */
        if (d.tier == (uint32_t)SIOQ_TIER_AFFINE_Q4_G64) {
            if (d.rows == 0u || d.cols == 0u || (d.cols & 63u) != 0u) {
                sioq_reader_close(r);
                return SIOQ_ERR_INVALID_ARG;
            }
            const uint64_t need_codes = (uint64_t)d.rows * (uint64_t)(d.cols >> 1u);
            const uint64_t n_groups = (uint64_t)d.rows * (uint64_t)(d.cols >> 6u);
            const bool split_sb = (d.aux_bytes >= n_groups * 2ULL && d.scale_bytes >= n_groups * 2ULL);
            const bool packed_sb = (d.scale_bytes >= n_groups * 4ULL);
            if (d.data_bytes < need_codes || (!packed_sb && !split_sb)) {
                sioq_reader_close(r);
                return SIOQ_ERR_INVALID_ARG;
            }
        }
        /* SIOQ v0.7.0: validate 6-bit affine g64 (6.50 bpw: 3B/4w + per-64 (scale,bias) pairs) */
        if (d.tier == (uint32_t)SIOQ_TIER_AFFINE_Q6_G64) {
            if (d.rows == 0u || d.cols == 0u || (d.cols & 63u) != 0u) {
                sioq_reader_close(r);
                return SIOQ_ERR_INVALID_ARG;
            }
            const uint64_t need_codes = (uint64_t)d.rows * (uint64_t)(d.cols >> 2u) * 3ULL;
            const uint64_t n_groups = (uint64_t)d.rows * (uint64_t)(d.cols >> 6u);
            const bool split_sb = (d.aux_bytes >= n_groups * 2ULL && d.scale_bytes >= n_groups * 2ULL);
            const bool packed_sb = (d.scale_bytes >= n_groups * 4ULL);
            if (d.data_bytes < need_codes || (!packed_sb && !split_sb)) {
                sioq_reader_close(r);
                return SIOQ_ERR_INVALID_ARG;
            }
        }
        /* SIOQ v0.8.0 / v0.9.5: validate HI6 (4+2 split-plane u6 -> signed int8, I8_ROT or I8_BLK128) */
        if (d.tier == (uint32_t)SIOQ_TIER_HI6) {
            if (d.rows == 0u || d.cols == 0u || (d.cols & 127u) != 0u ||
                (d.act_mode != (uint32_t)SIOQ_ACT_I8_ROT && d.act_mode != (uint32_t)SIOQ_ACT_I8_BLK128)) {
                sioq_reader_close(r);
                return SIOQ_ERR_INVALID_ARG;
            }
            if (d.cols > SIOQ_INT8_K_MAX) {
                sioq_reader_close(r);
                return SIOQ_ERR_OVERFLOW;
            }
            const uint64_t need_codes = (uint64_t)d.rows * (uint64_t)(d.cols >> 2u) * 3ULL;
            uint64_t need_scales = 0ULL;
            if (d.scale_mode == (uint32_t)SIOQ_SCALE_HI_ROW_F16) {
                need_scales = (uint64_t)d.rows * 2ULL;
            } else if (d.scale_mode == (uint32_t)SIOQ_SCALE_HI_G128_F16) {
                need_scales = (uint64_t)d.rows * (uint64_t)(d.cols >> 7u) * 2ULL;
            } else {
                sioq_reader_close(r);
                return SIOQ_ERR_INVALID_ARG;
            }
            if (d.data_bytes < need_codes || d.scale_bytes < need_scales) {
                sioq_reader_close(r);
                return SIOQ_ERR_INVALID_ARG;
            }
        }
        /* SIOQ v0.8.0 / v0.9.0: validate HI4 (sym int4 + per-16 4b sub-scale + FP16 super-scale).
         * Supports both v0.9 contiguous scales=[super_f16 | sub_u4] (aux_bytes=0) and legacy v0.8 split. */
        if (d.tier == (uint32_t)SIOQ_TIER_HI4) {
            if (d.rows == 0u || d.cols == 0u || (d.cols & 127u) != 0u ||
                (d.act_mode != (uint32_t)SIOQ_ACT_I8_ROT && d.act_mode != (uint32_t)SIOQ_ACT_I8_BLK128)) {
                sioq_reader_close(r);
                return SIOQ_ERR_INVALID_ARG;
            }
            if (d.cols > SIOQ_INT8_K_MAX) {
                sioq_reader_close(r);
                return SIOQ_ERR_OVERFLOW;
            }
            if (d.scale_mode != (uint32_t)SIOQ_SCALE_HI4_G128_U4 &&
                d.scale_mode != (uint32_t)SIOQ_SCALE_HI4_ROW_U4 &&
                d.scale_mode != (uint32_t)SIOQ_SCALE_HI_ROW_F16) {
                sioq_reader_close(r);
                return SIOQ_ERR_INVALID_ARG;
            }
            const uint64_t need_codes = (uint64_t)d.rows * (uint64_t)(d.cols >> 1u);
            const uint64_t need_subscales = (uint64_t)d.rows * (uint64_t)(d.cols >> 5u);
            const uint64_t need_super = (d.scale_mode == (uint32_t)SIOQ_SCALE_HI4_ROW_U4 ||
                                         d.scale_mode == (uint32_t)SIOQ_SCALE_HI_ROW_F16)
                                            ? ((uint64_t)d.rows * 2ULL)
                                            : ((uint64_t)d.rows * (uint64_t)(d.cols >> 7u) * 2ULL);
            const bool packed_v9 = (d.scale_bytes >= need_super + need_subscales);
            const bool split_v8  = (d.scale_bytes >= need_subscales && d.aux_bytes >= need_super);
            if (d.data_bytes < need_codes || (!packed_v9 && !split_v8)) {
                sioq_reader_close(r);
                return SIOQ_ERR_INVALID_ARG;
            }
        }
        /* SIOQ v0.9.3: validate HSQ4 (zero-LUT HSQ4-Unif-G8 or 16B-LUT HSQ4-Gauss-G16-U4). */
        if (d.tier == (uint32_t)SIOQ_TIER_HSQ4) {
            if (d.rows == 0u || d.cols == 0u || (d.cols & 127u) != 0u ||
                (d.act_mode != (uint32_t)SIOQ_ACT_I8_ROT && d.act_mode != (uint32_t)SIOQ_ACT_I8_BLK128)) {
                sioq_reader_close(r);
                return SIOQ_ERR_INVALID_ARG;
            }
            if (d.cols > SIOQ_INT8_K_MAX) {
                sioq_reader_close(r);
                return SIOQ_ERR_OVERFLOW;
            }
            const uint64_t need_codes = (uint64_t)d.rows * (uint64_t)(d.cols >> 1u);
            const uint64_t need_super = (uint64_t)d.rows * 2ULL;
            uint64_t need_subscales = 0ULL;
            if (d.scale_mode == (uint32_t)SIOQ_SCALE_HSQ4_ROW_U2_G8) {
                /* 2 bits per 8 weights = 1 byte per 32 weights */
                need_subscales = (uint64_t)d.rows * (uint64_t)(d.cols >> 5u);
            } else if (d.scale_mode == (uint32_t)SIOQ_SCALE_HSQ4_ROW_U4_G16) {
                /* 4 bits per 16 weights = 1 byte per 32 weights */
                need_subscales = (uint64_t)d.rows * (uint64_t)(d.cols >> 5u);
            } else {
                sioq_reader_close(r);
                return SIOQ_ERR_INVALID_ARG;
            }
            if (d.data_bytes < need_codes || d.scale_bytes < need_super + need_subscales) {
                sioq_reader_close(r);
                return SIOQ_ERR_INVALID_ARG;
            }
        }
        /* SIOQ v0.9.3: validate PRQ_I8 / PRQ_FP4 (16-bit seed per 8 weights + per-row FP16 scale). */
        if (d.tier == (uint32_t)SIOQ_TIER_PRQ_I8 || d.tier == (uint32_t)SIOQ_TIER_PRQ_FP4) {
            if (d.rows == 0u || d.cols == 0u || (d.cols & 7u) != 0u) {
                sioq_reader_close(r);
                return SIOQ_ERR_INVALID_ARG;
            }
            if (d.tier == (uint32_t)SIOQ_TIER_PRQ_I8 && d.cols > SIOQ_INT8_K_MAX) {
                sioq_reader_close(r);
                return SIOQ_ERR_OVERFLOW;
            }
            const uint64_t need_seeds = (uint64_t)d.rows * (uint64_t)(d.cols >> 3u) * 2ULL;
            const uint64_t need_scales = (uint64_t)d.rows * 2ULL;
            if (d.data_bytes < need_seeds || d.scale_bytes < need_scales) {
                sioq_reader_close(r);
                return SIOQ_ERR_INVALID_ARG;
            }
        }
        /* SIOQ v0.9.3: validate L0_BF16_TOP3 (lossless bit-exact BF16 exponent packing). */
        if (d.tier == (uint32_t)SIOQ_TIER_L0_BF16_TOP3) {
            if (d.rows == 0u || d.cols == 0u ||
                d.scale_mode != (uint32_t)SIOQ_SCALE_L0_TOP3_EXP ||
                d.data_bytes < (uint64_t)d.rows * (uint64_t)d.cols ||
                d.scale_bytes < 4ULL) {
                sioq_reader_close(r);
                return SIOQ_ERR_INVALID_ARG;
            }
        }
        /* SIOQ v0.8.0: validate AUX_BLOB (fail closed on unknown required=1 subtype; skip optional) */
        if (d.tier == (uint32_t)SIOQ_TIER_AUX_BLOB) {
            const uint8_t subtype = d.reserved[8];
            const bool is_req = (d.reserved[10] & SIOQ_AUX_FLAG_REQUIRED) != 0u;
            const bool is_known = (subtype > 0u && subtype < 32u &&
                                   (known_aux_subtype_mask & (1u << subtype)) != 0u);
            if (d.data_bytes == 0ULL) {
                sioq_reader_close(r);
                return SIOQ_ERR_INVALID_ARG;
            }
            if (!is_known && is_req) {
                sioq_reader_close(r);
                return SIOQ_ERR_UNSUPPORTED;
            }
            if (subtype == (uint8_t)SIOQ_AUX_SUBTYPE_PLE_TABLE &&
                d.reserved[11] > SIOQ_PLE_ENC_MAX && is_req) {
                sioq_reader_close(r);
                return SIOQ_ERR_UNSUPPORTED;
            }
        }
        uint64_t shard_sz = r->shards[d.shard_index].size;
        if (validate_range(d.data_offset, d.data_bytes, shard_sz, (uint64_t)r->payload_align_bytes) != SIOQ_OK ||
            validate_range(d.scale_offset, d.scale_bytes, shard_sz, (uint64_t)r->payload_align_bytes) != SIOQ_OK ||
            validate_range(d.aux_offset, d.aux_bytes, shard_sz, (uint64_t)r->payload_align_bytes) != SIOQ_OK) {
            sioq_reader_close(r);
            return SIOQ_ERR_INVALID_ARG;
        }
        /* v0.9.1: if a PLE_TABLE AUX_BLOB carries a self-describing "SIOQPLE1" header, validate it */
        if (d.tier == (uint32_t)SIOQ_TIER_AUX_BLOB &&
            d.reserved[8] == (uint8_t)SIOQ_AUX_SUBTYPE_PLE_TABLE &&
            d.data_bytes >= (uint64_t)sizeof(sioq_ple_table_header_t)) {
            const uint8_t *ple_ptr = (const uint8_t *)r->shards[d.shard_index].base + d.data_offset;
            uint64_t ple_magic = 0ULL;
            memcpy(&ple_magic, ple_ptr, sizeof(ple_magic));
            if (ple_magic == SIOQ_PLE_MAGIC) {
                sioq_ple_table_header_t ple_hdr;
                if (!sioq_ple_table_validate(ple_ptr, (size_t)d.data_bytes, &ple_hdr)) {
                    sioq_reader_close(r);
                    return SIOQ_ERR_BAD_CRC;
                }
                if (d.reserved[11] != 0u && ple_hdr.encoding != (uint32_t)d.reserved[11]) {
                    sioq_reader_close(r);
                    return SIOQ_ERR_INVALID_ARG;
                }
            }
        }
        /* v0.9.2: if an EXPERT_SENSITIVITY AUX_BLOB carries a "SIQSENS1" header, validate it */
        if (d.tier == (uint32_t)SIOQ_TIER_AUX_BLOB &&
            d.reserved[8] == (uint8_t)SIOQ_AUX_SUBTYPE_EXPERT_SENSITIVITY &&
            d.data_bytes >= (uint64_t)sizeof(sioq_expert_sens_header_t)) {
            const uint8_t *sens_ptr = (const uint8_t *)r->shards[d.shard_index].base + d.data_offset;
            uint64_t sens_magic = 0ULL;
            memcpy(&sens_magic, sens_ptr, sizeof(sens_magic));
            if (sens_magic == SIOQ_SENS_MAGIC) {
                sioq_expert_sens_header_t sens_hdr;
                if (!sioq_expert_sens_validate(sens_ptr, (size_t)d.data_bytes, &sens_hdr)) {
                    sioq_reader_close(r);
                    return SIOQ_ERR_BAD_CRC;
                }
            }
        }
        /* v0.9.7: if a KV_CHANNEL_MEAN AUX_BLOB carries a "SIQKVMN1" header, validate it */
        if (d.tier == (uint32_t)SIOQ_TIER_AUX_BLOB &&
            d.reserved[8] == (uint8_t)SIOQ_AUX_SUBTYPE_KV_CHANNEL_MEAN &&
            d.data_bytes >= (uint64_t)sizeof(sioq_kv_channel_mean_header_t)) {
            const uint8_t *kv_ptr = (const uint8_t *)r->shards[d.shard_index].base + d.data_offset;
            uint64_t kv_magic = 0ULL;
            memcpy(&kv_magic, kv_ptr, sizeof(kv_magic));
            if (kv_magic == SIOQ_KV_MEAN_MAGIC) {
                sioq_kv_channel_mean_header_t kv_hdr;
                if (!sioq_kv_channel_mean_validate(kv_ptr, (size_t)d.data_bytes, &kv_hdr)) {
                    sioq_reader_close(r);
                    return SIOQ_ERR_BAD_CRC;
                }
            }
        }
        /* v0.9.7 CVQ W5: validate 128-neuron variable-rate slab table in aux */
        if (d.tier == (uint32_t)SIOQ_TIER_SLAB_TRELLIS_I8) {
            const uint32_t num_slabs = d.rows >> 7u;
            const uint64_t need_aux = (uint64_t)num_slabs * (uint64_t)sizeof(sioq_slab_desc_t);
            if (d.aux_bytes != need_aux) {
                sioq_reader_close(r);
                return SIOQ_ERR_INVALID_ARG;
            }
            const sioq_slab_desc_t *slabs =
                (const sioq_slab_desc_t *)((const uint8_t *)r->shards[d.shard_index].base + d.aux_offset);
            sioq_status_t vst = sioq_slab_trellis_validate(slabs, num_slabs, d.rows, d.cols, d.data_bytes);
            if (vst != SIOQ_OK) {
                sioq_reader_close(r);
                return vst;
            }
        }
        /* SIOQ v6: validate per-expert mixed-tier table in aux */
        if (d.tier == (uint32_t)SIOQ_TIER_MIXED_EXPERT_BANK) {
            uint64_t need_aux = (uint64_t)d.num_experts * (uint64_t)sizeof(sioq_expert_tier_entry_t);
            if (d.num_experts == 0u || d.aux_bytes < need_aux) {
                sioq_reader_close(r);
                return SIOQ_ERR_INVALID_ARG;
            }
            const sioq_expert_tier_entry_t *entries =
                (const sioq_expert_tier_entry_t *)((const uint8_t *)r->shards[d.shard_index].base + d.aux_offset);
            for (uint32_t e = 0u; e < d.num_experts; e++) {
                sioq_expert_tier_entry_t ent;
                memcpy(&ent, &entries[e], sizeof(ent));
                if (!sioq_tier_supported_by_version((uint32_t)ent.sub_tier, eff_max_major) ||
                    (hdr0.version_major <= SIOQ_VERSION_MAJOR_V7 && (uint32_t)ent.sub_tier > SIOQ_TIER_MAX_V7) ||
                    !sioq_codebook_is_valid((uint32_t)ent.codebook) ||
                    (ent.sub_tier == (uint16_t)SIOQ_TIER_TRELLIS_I8 &&
                     !sioq_codebook_is_trellis((uint32_t)ent.codebook))) {
                    sioq_reader_close(r);
                    return SIOQ_ERR_UNSUPPORTED;
                }
                if (ent.expert_id != e ||
                    (ent.data_rel_off & (SIOQ_STRIPE_ALIGN - 1ULL)) != 0ULL ||
                    ent.data_rel_off > d.data_bytes ||
                    (uint64_t)ent.data_bytes > d.data_bytes - ent.data_rel_off ||
                    (uint64_t)ent.scale_rel_off > d.scale_bytes ||
                    (uint64_t)ent.scale_bytes > d.scale_bytes - (uint64_t)ent.scale_rel_off) {
                    sioq_reader_close(r);
                    return SIOQ_ERR_INVALID_ARG;
                }
            }
        }
    }

    *out_reader = r;
    return SIOQ_OK;
}

uint16_t sioq_reader_version_major(const sioq_reader_t *r) {
    return r ? r->version_major : 0u;
}

uint16_t sioq_reader_version_minor(const sioq_reader_t *r) {
    return r ? r->version_minor : 0u;
}

uint32_t sioq_reader_flags(const sioq_reader_t *r) {
    return r ? r->flags : 0u;
}

uint16_t sioq_reader_abi_flags(const sioq_reader_t *r) {
    return r ? r->abi_flags : 0u;
}

sioq_layout_abi_t sioq_reader_layout_abi(const sioq_reader_t *r) {
    return r ? r->layout_abi : SIOQ_ABI_DEFAULT;
}

uint32_t sioq_reader_payload_align(const sioq_reader_t *r) {
    return r ? r->payload_align_bytes : (uint32_t)SIOQ_PAGE_ALIGN;
}

bool sioq_reader_kv_profile(const sioq_reader_t *r, sioq_kv_profile_t *out_profile) {
    if (!r || !r->has_kv_profile) {
        if (out_profile) memset(out_profile, 0, sizeof(*out_profile));
        return false;
    }
    if (out_profile) {
        *out_profile = r->kv_profile;
    }
    return true;
}

sioq_status_t sioq_reader_shard_mapping(const sioq_reader_t *r,
                                        uint32_t shard_idx,
                                        const void **out_base,
                                        uint64_t *out_size) {
    if (!r || shard_idx >= r->shard_count) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (out_base) *out_base = r->shards[shard_idx].base;
    if (out_size) *out_size = r->shards[shard_idx].size;
    return SIOQ_OK;
}

bool sioq_reader_source_sha256(const sioq_reader_t *r, uint8_t out_sha256[32]) {
    if (!r) {
        if (out_sha256) memset(out_sha256, 0, 32u);
        return false;
    }
    if (out_sha256) {
        memcpy(out_sha256, r->source_sha256, 32u);
    }
    uint8_t acc = 0u;
    for (size_t i = 0; i < 32u; i++) {
        acc |= r->source_sha256[i];
    }
    return acc != 0u;
}

static bool sha256_is_nonzero(const uint8_t s[32]) {
    uint8_t acc = 0u;
    for (size_t i = 0; i < 32u; i++) acc |= s[i];
    return acc != 0u;
}

bool sioq_reader_weights_sha256(const sioq_reader_t *r, uint8_t out_sha256[32]) {
    if (!r) {
        if (out_sha256) memset(out_sha256, 0, 32u);
        return false;
    }
    if (out_sha256) memcpy(out_sha256, r->weights_sha256, 32u);
    return sha256_is_nonzero(r->weights_sha256);
}

bool sioq_reader_drafter_target_sha256(const sioq_reader_t *r, uint8_t out_sha256[32]) {
    if (!r) {
        if (out_sha256) memset(out_sha256, 0, 32u);
        return false;
    }
    if (out_sha256) memcpy(out_sha256, r->drafter_target_sha256, 32u);
    return sha256_is_nonzero(r->drafter_target_sha256);
}

bool sioq_drafter_matches_target(const sioq_reader_t *drafter, const sioq_reader_t *target) {
    if (!drafter || !target) return false;
    if (!sha256_is_nonzero(drafter->drafter_target_sha256)) return false;
    /* Match either pinned quantized target weights_sha256 OR generic base-model source_sha256 */
    if (sha256_is_nonzero(target->weights_sha256) &&
        memcmp(drafter->drafter_target_sha256, target->weights_sha256, 32u) == 0) {
        return true;
    }
    if (sha256_is_nonzero(target->source_sha256) &&
        memcmp(drafter->drafter_target_sha256, target->source_sha256, 32u) == 0) {
        return true;
    }
    return false;
}

uint32_t sioq_reader_tensor_count(const sioq_reader_t *r) {
    return r ? r->tensor_count : 0u;
}

uint32_t sioq_reader_shard_count(const sioq_reader_t *r) {
    return r ? r->shard_count : 0u;
}

sioq_profile_t sioq_reader_profile(const sioq_reader_t *r) {
    return r ? r->profile : SIOQ_PROFILE_L0_LOSSLESS;
}

const sioq_tensor_desc_t *sioq_reader_tensor_at(const sioq_reader_t *r, uint32_t idx) {
    if (!r || idx >= r->tensor_count) {
        return NULL;
    }
    return &r->descs[idx];
}

const sioq_tensor_desc_t *sioq_reader_find_tensor(const sioq_reader_t *r, const char *name) {
    if (!r || !name) {
        return NULL;
    }
    for (uint32_t i = 0; i < r->tensor_count; i++) {
        if (strncmp(r->descs[i].name, name, SIOQ_MAX_NAME_LEN) == 0) {
            return &r->descs[i];
        }
    }
    return NULL;
}

sioq_status_t sioq_reader_tensor_views(const sioq_reader_t *r,
                                       const sioq_tensor_desc_t *desc,
                                       const void **out_data,
                                       const void **out_scales,
                                       const void **out_aux) {
    if (!r || !desc || desc->shard_index >= r->shard_count) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const sioq_reader_shard_t *sh = &r->shards[desc->shard_index];
    const uint64_t align_b = (uint64_t)r->payload_align_bytes;
    if (validate_range(desc->data_offset, desc->data_bytes, sh->size, align_b) != SIOQ_OK ||
        validate_range(desc->scale_offset, desc->scale_bytes, sh->size, align_b) != SIOQ_OK ||
        validate_range(desc->aux_offset, desc->aux_bytes, sh->size, align_b) != SIOQ_OK) {
        return SIOQ_ERR_INVALID_ARG;
    }

    const uint8_t *base = (const uint8_t *)sh->base;
    if (out_data) {
        *out_data = (desc->data_bytes > 0ULL) ? (const void *)(base + desc->data_offset) : NULL;
    }
    if (out_scales) {
        *out_scales = (desc->scale_bytes > 0ULL) ? (const void *)(base + desc->scale_offset) : NULL;
    }
    if (out_aux) {
        *out_aux = (desc->aux_bytes > 0ULL) ? (const void *)(base + desc->aux_offset) : NULL;
    }
    return SIOQ_OK;
}

sioq_status_t sioq_reader_verify_all(const sioq_reader_t *r) {
    if (!r) {
        return SIOQ_ERR_INVALID_ARG;
    }
    for (uint32_t s = 0; s < r->shard_count; s++) {
        sioq_file_header_t hdr;
        sioq_status_t st = validate_shard_header(r->shards[s].base, r->shards[s].size, s, &hdr);
        if (st != SIOQ_OK) return st;
    }

    for (uint32_t i = 0; i < r->tensor_count; i++) {
        const sioq_tensor_desc_t *d = &r->descs[i];
        const void *data = NULL, *scales = NULL, *aux = NULL;
        sioq_status_t st = sioq_reader_tensor_views(r, d, &data, &scales, &aux);
        if (st != SIOQ_OK) return st;

        uint32_t crc = 0u;
        if (d->data_bytes > 0ULL) {
            crc = sioq_crc32c(data, (size_t)d->data_bytes, crc);
        }
        if (d->scale_bytes > 0ULL) {
            crc = sioq_crc32c(scales, (size_t)d->scale_bytes, crc);
        }
        if (d->aux_bytes > 0ULL) {
            crc = sioq_crc32c(aux, (size_t)d->aux_bytes, crc);
        }
        if (crc != d->payload_crc32) {
            return SIOQ_ERR_BAD_CRC;
        }
    }
    return SIOQ_OK;
}

/* =========================================================================
 * v0.9.0 Library-Computed Logical Identity & Single-Pass Lossless ABI Repack
 * ========================================================================= */

typedef struct {
    uint32_t    idx;
    const char *name;
    uint8_t     aux_subtype;
} sioq_sort_entry_t;

static int cmp_weight_entries(const void *a, const void *b) {
    const sioq_sort_entry_t *ea = (const sioq_sort_entry_t *)a;
    const sioq_sort_entry_t *eb = (const sioq_sort_entry_t *)b;
    int c = strncmp(ea->name, eb->name, SIOQ_MAX_NAME_LEN);
    if (c != 0) return c;
    return (ea->idx < eb->idx) ? -1 : (ea->idx > eb->idx ? 1 : 0);
}

static int cmp_req_aux_entries(const void *a, const void *b) {
    const sioq_sort_entry_t *ea = (const sioq_sort_entry_t *)a;
    const sioq_sort_entry_t *eb = (const sioq_sort_entry_t *)b;
    if (ea->aux_subtype != eb->aux_subtype) {
        return (ea->aux_subtype < eb->aux_subtype) ? -1 : 1;
    }
    return cmp_weight_entries(a, b);
}

/* Canonicalize FP8 E4M3FN byte stream (scrub -0.0 0x80 -> +0.0 0x00) for hash invariance */
static void sha256_update_fp8_canonical(sioq_sha256_ctx_t *ctx, const uint8_t *data, size_t len) {
    uint8_t tmp[4096];
    size_t off = 0u;
    while (off < len) {
        size_t chunk = (len - off > sizeof(tmp)) ? sizeof(tmp) : (len - off);
        for (size_t i = 0u; i < chunk; ++i) {
            uint8_t b = data[off + i];
            tmp[i] = (b == 0x80u) ? 0x00u : b;
        }
        sha256_update(ctx, tmp, chunk);
        off += chunk;
    }
}

/* Re-scale FP8 scale payload by factor (2.0f for E4M3FN -> E4M3FNUZ, 0.5f for inverse) */
static sioq_status_t fp8_rescale_buffer(uint32_t scale_mode, const uint8_t *src, size_t len,
                                        bool mul_by_two, uint8_t *dst) {
    if (len == 0u) return SIOQ_OK;
    if (scale_mode == (uint32_t)SIOQ_SCALE_UE8M0_RAW) {
        for (size_t i = 0u; i < len; ++i) {
            uint8_t e = src[i];
            if (e == 0xFFu) {
                dst[i] = e;
            } else if (mul_by_two) {
                if (e >= 254u) return SIOQ_ERR_OVERFLOW;
                dst[i] = (uint8_t)(e + 1u);
            } else {
                if (e == 0u) return SIOQ_ERR_OVERFLOW;
                dst[i] = (uint8_t)(e - 1u);
            }
        }
        return SIOQ_OK;
    }
    const float factor = mul_by_two ? 2.0f : 0.5f;
    /* Default FP16 scale arrays (TILE128_FP16, G32_FP16_*, HI_*_F16, etc.) */
    if ((len & 1u) != 0u) return SIOQ_ERR_INVALID_ARG;
    for (size_t i = 0u; i < len; i += 2u) {
        uint16_t h;
        memcpy(&h, src + i, 2u);
        uint16_t h2 = sioq_f32_to_f16(sioq_f16_to_f32(h) * factor);
        memcpy(dst + i, &h2, 2u);
    }
    return SIOQ_OK;
}

sioq_status_t sioq_compute_weights_sha256(const sioq_reader_t *r, uint8_t out_sha256[32]) {
    if (!r || !out_sha256) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint32_t n = r->tensor_count;
    sioq_sort_entry_t *weights = (n > 0u) ? (sioq_sort_entry_t *)malloc((size_t)n * sizeof(sioq_sort_entry_t)) : NULL;
    sioq_sort_entry_t *req_aux = (n > 0u) ? (sioq_sort_entry_t *)malloc((size_t)n * sizeof(sioq_sort_entry_t)) : NULL;
    if (n > 0u && (!weights || !req_aux)) {
        free(weights);
        free(req_aux);
        return SIOQ_ERR_OOM;
    }

    uint32_t nw = 0u, na = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        const sioq_tensor_desc_t *d = &r->descs[i];
        if (d->tier == (uint32_t)SIOQ_TIER_AUX_BLOB) {
            if (sioq_desc_aux_is_required(d)) {
                req_aux[na].idx = i;
                req_aux[na].name = d->name;
                req_aux[na].aux_subtype = sioq_desc_aux_subtype(d);
                na++;
            }
        } else {
            weights[nw].idx = i;
            weights[nw].name = d->name;
            weights[nw].aux_subtype = 0u;
            nw++;
        }
    }
    if (nw > 1u) qsort(weights, nw, sizeof(sioq_sort_entry_t), cmp_weight_entries);
    if (na > 1u) qsort(req_aux, na, sizeof(sioq_sort_entry_t), cmp_req_aux_entries);

    sioq_sha256_ctx_t ctx;
    sha256_init(&ctx);
    static const char k_domain[16] = "SIOQ-WEIGHTS-V9";
    sha256_update(&ctx, k_domain, 16u); /* includes trailing NUL */
    sha256_u32_le(&ctx, nw);
    sha256_u32_le(&ctx, na);

    const bool is_cdna3_fnuz = (r->layout_abi == SIOQ_ABI_AMD_CDNA3 &&
                                (r->abi_flags & SIOQ_ABI_FLAG_CDNA3_FNUZ) != 0u);
    const bool is_fp6_split  = ((r->abi_flags & SIOQ_ABI_FLAG_FP6_SPLIT_4_2) != 0u);

    for (uint32_t k = 0u; k < nw; ++k) {
        const sioq_tensor_desc_t *d = &r->descs[weights[k].idx];
        const void *data = NULL, *scales = NULL, *aux = NULL;
        sioq_status_t st = sioq_reader_tensor_views(r, d, &data, &scales, &aux);
        if (st != SIOQ_OK) {
            free(weights);
            free(req_aux);
            return st;
        }
        const size_t nlen = strnlen(d->name, SIOQ_MAX_NAME_LEN);
        sha256_u32_le(&ctx, (uint32_t)nlen);
        sha256_update(&ctx, d->name, nlen);
        sha256_u32_le(&ctx, d->tier);
        sha256_u32_le(&ctx, d->act_mode);
        sha256_u32_le(&ctx, d->rotation);
        sha256_u32_le(&ctx, d->scale_mode);
        sha256_u32_le(&ctx, d->codebook);
        sha256_u16_le(&ctx, d->rate_q4);
        sha256_u16_le(&ctx, d->state_bits);
        sha256_u32_le(&ctx, d->rows);
        sha256_u32_le(&ctx, d->cols);
        sha256_u32_le(&ctx, d->num_experts);
        sha256_u32_le(&ctx, d->split_k_groups);
        sha256_u64_le(&ctx, d->rot_seed_left);
        sha256_u64_le(&ctx, d->rot_seed_right);
        sha256_update(&ctx, d->reserved, 8u);

        sha256_u64_le(&ctx, d->data_bytes);
        if (d->data_bytes > 0ULL) {
            const bool is_fp6 = (d->tier == (uint32_t)SIOQ_TIER_FP6_E2M3 ||
                                 d->tier == (uint32_t)SIOQ_TIER_FP6_E3M2);
            if (d->tier == (uint32_t)SIOQ_TIER_FP8_E4M3) {
                sha256_update_fp8_canonical(&ctx, (const uint8_t *)data, (size_t)d->data_bytes);
            } else if (is_fp6_split && is_fp6 && d->rows > 0u && d->cols > 0u && (d->cols & 31u) == 0u &&
                       d->data_bytes == (uint64_t)d->rows * (uint64_t)(d->cols >> 2u) * 3ULL) {
                /* Un-permute row-by-row back to canonical 3-byte packed FP6 order */
                const size_t row_bytes = (size_t)(d->cols >> 2u) * 3u;
                uint8_t *row_canon = (uint8_t *)malloc(row_bytes);
                if (!row_canon) {
                    free(weights);
                    free(req_aux);
                    return SIOQ_ERR_OOM;
                }
                const uint8_t *src_b = (const uint8_t *)data;
                for (uint32_t rr = 0u; rr < d->rows; ++rr) {
                    sioq_status_t ust = sioq_fp6_unpack_split_4_2(src_b + (size_t)rr * row_bytes,
                                                                  1u, d->cols, row_canon);
                    if (ust != SIOQ_OK) {
                        free(row_canon);
                        free(weights);
                        free(req_aux);
                        return ust;
                    }
                    sha256_update(&ctx, row_canon, row_bytes);
                }
                free(row_canon);
            } else {
                sha256_update(&ctx, data, (size_t)d->data_bytes);
            }
        }
        sha256_u64_le(&ctx, d->scale_bytes);
        if (d->scale_bytes > 0ULL) {
            if (is_cdna3_fnuz && d->tier == (uint32_t)SIOQ_TIER_FP8_E4M3) {
                uint8_t *sc_norm = (uint8_t *)malloc((size_t)d->scale_bytes);
                if (!sc_norm) {
                    free(weights);
                    free(req_aux);
                    return SIOQ_ERR_OOM;
                }
                st = fp8_rescale_buffer(d->scale_mode, (const uint8_t *)scales,
                                        (size_t)d->scale_bytes, false, sc_norm);
                if (st != SIOQ_OK) {
                    free(sc_norm);
                    free(weights);
                    free(req_aux);
                    return st;
                }
                sha256_update(&ctx, sc_norm, (size_t)d->scale_bytes);
                free(sc_norm);
            } else {
                sha256_update(&ctx, scales, (size_t)d->scale_bytes);
            }
        }
        sha256_u64_le(&ctx, d->aux_bytes);
        if (d->aux_bytes > 0ULL) {
            sha256_update(&ctx, aux, (size_t)d->aux_bytes);
        }
    }

    for (uint32_t k = 0u; k < na; ++k) {
        const sioq_tensor_desc_t *d = &r->descs[req_aux[k].idx];
        const void *data = NULL, *scales = NULL, *aux = NULL;
        sioq_status_t st = sioq_reader_tensor_views(r, d, &data, &scales, &aux);
        if (st != SIOQ_OK) {
            free(weights);
            free(req_aux);
            return st;
        }
        const size_t nlen = strnlen(d->name, SIOQ_MAX_NAME_LEN);
        sha256_u32_le(&ctx, (uint32_t)nlen);
        sha256_update(&ctx, d->name, nlen);
        sha256_update(&ctx, &d->reserved[8], 3u); /* subtype, version, flags */
        sha256_u64_le(&ctx, d->data_bytes);
        if (d->data_bytes > 0ULL) sha256_update(&ctx, data, (size_t)d->data_bytes);
        sha256_u64_le(&ctx, d->scale_bytes);
        if (d->scale_bytes > 0ULL) sha256_update(&ctx, scales, (size_t)d->scale_bytes);
        sha256_u64_le(&ctx, d->aux_bytes);
        if (d->aux_bytes > 0ULL) sha256_update(&ctx, aux, (size_t)d->aux_bytes);
    }

    sha256_final(&ctx, out_sha256);
    free(weights);
    free(req_aux);
    return SIOQ_OK;
}

sioq_status_t sioq_fp6_pack_split_4_2(const uint8_t *src_packed_3b,
                                      uint32_t rows,
                                      uint32_t cols,
                                      uint8_t *dst_split_4_2) {
    if (!src_packed_3b || !dst_split_4_2 || rows == 0u || cols == 0u || (cols & 31u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const size_t lo_bytes = (size_t)(cols >> 1u);
    const size_t hi_bytes = (size_t)(cols >> 2u);
    const size_t row_bytes = lo_bytes + hi_bytes;
    const uint32_t n_grp4 = cols >> 2u;
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint8_t *sp = src_packed_3b + (size_t)r * row_bytes;
        uint8_t *lo = dst_split_4_2 + (size_t)r * row_bytes;
        uint8_t *hi = lo + lo_bytes;
        for (uint32_t g = 0u; g < n_grp4; ++g) {
            const uint32_t b0 = sp[g * 3u + 0u];
            const uint32_t b1 = sp[g * 3u + 1u];
            const uint32_t b2 = sp[g * 3u + 2u];
            const uint32_t bits24 = b0 | (b1 << 8u) | (b2 << 16u);
            const uint32_t c0 = (bits24 >>  0u) & 0x3Fu;
            const uint32_t c1 = (bits24 >>  6u) & 0x3Fu;
            const uint32_t c2 = (bits24 >> 12u) & 0x3Fu;
            const uint32_t c3 = (bits24 >> 18u) & 0x3Fu;
            lo[g * 2u + 0u] = (uint8_t)((c0 & 0x0Fu) | ((c1 & 0x0Fu) << 4u));
            lo[g * 2u + 1u] = (uint8_t)((c2 & 0x0Fu) | ((c3 & 0x0Fu) << 4u));
            hi[g] = (uint8_t)(((c0 >> 4u) & 3u) |
                              (((c1 >> 4u) & 3u) << 2u) |
                              (((c2 >> 4u) & 3u) << 4u) |
                              (((c3 >> 4u) & 3u) << 6u));
        }
    }
    return SIOQ_OK;
}

sioq_status_t sioq_fp6_unpack_split_4_2(const uint8_t *src_split_4_2,
                                        uint32_t rows,
                                        uint32_t cols,
                                        uint8_t *dst_packed_3b) {
    if (!src_split_4_2 || !dst_packed_3b || rows == 0u || cols == 0u || (cols & 31u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const size_t lo_bytes = (size_t)(cols >> 1u);
    const size_t hi_bytes = (size_t)(cols >> 2u);
    const size_t row_bytes = lo_bytes + hi_bytes;
    const uint32_t n_grp4 = cols >> 2u;
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint8_t *lo = src_split_4_2 + (size_t)r * row_bytes;
        const uint8_t *hi = lo + lo_bytes;
        uint8_t *dp = dst_packed_3b + (size_t)r * row_bytes;
        for (uint32_t g = 0u; g < n_grp4; ++g) {
            const uint32_t l0 = lo[g * 2u + 0u];
            const uint32_t l1 = lo[g * 2u + 1u];
            const uint32_t h  = hi[g];
            const uint32_t c0 = (l0 & 0x0Fu) | (((h >> 0u) & 3u) << 4u);
            const uint32_t c1 = (l0 >> 4u)   | (((h >> 2u) & 3u) << 4u);
            const uint32_t c2 = (l1 & 0x0Fu) | (((h >> 4u) & 3u) << 4u);
            const uint32_t c3 = (l1 >> 4u)   | (((h >> 6u) & 3u) << 4u);
            const uint32_t bits24 = c0 | (c1 << 6u) | (c2 << 12u) | (c3 << 18u);
            dp[g * 3u + 0u] = (uint8_t)(bits24 & 0xFFu);
            dp[g * 3u + 1u] = (uint8_t)((bits24 >> 8u) & 0xFFu);
            dp[g * 3u + 2u] = (uint8_t)((bits24 >> 16u) & 0xFFu);
        }
    }
    return SIOQ_OK;
}

sioq_status_t sioq_repack_abi(const char *src_dir,
                              const char *dst_dir,
                              sioq_layout_abi_t dst_abi,
                              uint32_t dst_align_bytes,
                              uint64_t max_shard_bytes) {
    if (!src_dir || !dst_dir || !is_valid_layout_abi((uint32_t)dst_abi)) {
        return SIOQ_ERR_INVALID_ARG;
    }

    sioq_reader_t *r = NULL;
    sioq_status_t st = sioq_reader_open(src_dir, &r);
    if (st != SIOQ_OK) return st;

    st = sioq_reader_verify_all(r);
    if (st != SIOQ_OK) {
        sioq_reader_close(r);
        return st;
    }

    uint8_t digest[32];
    st = sioq_compute_weights_sha256(r, digest);
    if (st != SIOQ_OK) {
        sioq_reader_close(r);
        return st;
    }

    sioq_writer_t *w = NULL;
    st = sioq_writer_open(dst_dir, r->profile, max_shard_bytes, &w);
    if (st != SIOQ_OK) {
        sioq_reader_close(r);
        return st;
    }

    st = sioq_writer_set_layout_abi(w, dst_abi, dst_align_bytes);
    if (st != SIOQ_OK) goto fail;

    uint16_t abi_flags = 0u;
    if (dst_abi == SIOQ_ABI_INTEL_XE2) {
        abi_flags |= SIOQ_ABI_FLAG_DISCRETE_STAGING;
    }

    const bool src_is_cdna3_fnuz = (r->layout_abi == SIOQ_ABI_AMD_CDNA3 &&
                                    (r->abi_flags & SIOQ_ABI_FLAG_CDNA3_FNUZ) != 0u);
    const bool dst_is_cdna3 = (dst_abi == SIOQ_ABI_AMD_CDNA3);
    const bool src_is_fp6_split = ((r->abi_flags & SIOQ_ABI_FLAG_FP6_SPLIT_4_2) != 0u);
    const bool dst_wants_fp6_split = (dst_abi == SIOQ_ABI_NV_SM12X || dst_abi == SIOQ_ABI_NV_SM100);
    bool touched_cdna3_fp8 = false;
    bool touched_fp6_split = false;

    uint32_t dst_flags = r->flags;
    if (dst_abi == SIOQ_ABI_CANONICAL) {
        dst_flags |= SIOQ_HDR_FLAG_CANONICAL;
    } else {
        dst_flags &= ~SIOQ_HDR_FLAG_CANONICAL;
    }
    dst_flags |= SIOQ_HDR_FLAG_WEIGHTS_SHA256;
    st = sioq_writer_set_flags(w, dst_flags);
    if (st != SIOQ_OK) goto fail;

    if (sha256_is_nonzero(r->source_sha256)) {
        st = sioq_writer_set_source_sha256(w, r->source_sha256);
        if (st != SIOQ_OK) goto fail;
    }
    st = sioq_writer_set_weights_sha256(w, digest);
    if (st != SIOQ_OK) goto fail;

    if (sha256_is_nonzero(r->drafter_target_sha256)) {
        st = sioq_writer_set_drafter_target_sha256(w, r->drafter_target_sha256);
        if (st != SIOQ_OK) goto fail;
    }
    if (r->has_kv_profile) {
        st = sioq_writer_set_kv_profile(w, &r->kv_profile);
        if (st != SIOQ_OK) goto fail;
    }

    for (uint32_t i = 0u; i < r->tensor_count; ++i) {
        const sioq_tensor_desc_t *d = &r->descs[i];
        const void *data = NULL, *scales = NULL, *aux = NULL;
        st = sioq_reader_tensor_views(r, d, &data, &scales, &aux);
        if (st != SIOQ_OK) goto fail;

        sioq_tensor_desc_t out_d = *d;
        const bool is_fp8 = (d->tier == (uint32_t)SIOQ_TIER_FP8_E4M3);
        const bool is_fp6 = (d->tier == (uint32_t)SIOQ_TIER_FP6_E2M3 ||
                             d->tier == (uint32_t)SIOQ_TIER_FP6_E3M2);
        const bool need_fn_to_fnuz = (is_fp8 && !src_is_cdna3_fnuz && dst_is_cdna3);
        const bool need_fnuz_to_fn = (is_fp8 && src_is_cdna3_fnuz && !dst_is_cdna3);
        const bool fp6_geom_ok = (is_fp6 && d->rows > 0u && d->cols > 0u && (d->cols & 31u) == 0u &&
                                  d->data_bytes == (uint64_t)d->rows * (uint64_t)(d->cols >> 2u) * 3ULL);
        const bool need_fp6_pack   = (fp6_geom_ok && !src_is_fp6_split && dst_wants_fp6_split);
        const bool need_fp6_unpack = (fp6_geom_ok &&  src_is_fp6_split && !dst_wants_fp6_split);

        if (need_fn_to_fnuz || need_fnuz_to_fn) {
            uint8_t *buf_data = (d->data_bytes > 0ULL) ? (uint8_t *)malloc((size_t)d->data_bytes) : NULL;
            uint8_t *buf_sc   = (d->scale_bytes > 0ULL) ? (uint8_t *)malloc((size_t)d->scale_bytes) : NULL;
            if ((d->data_bytes > 0ULL && !buf_data) || (d->scale_bytes > 0ULL && !buf_sc)) {
                free(buf_data);
                free(buf_sc);
                st = SIOQ_ERR_OOM;
                goto fail;
            }
            if (d->data_bytes > 0ULL) {
                const uint8_t *src_b = (const uint8_t *)data;
                for (size_t j = 0u; j < (size_t)d->data_bytes; ++j) {
                    /* Scrub 0x80 (-0.0 in E4M3FN, NaN in E4M3FNUZ!) -> 0x00 (+0.0) */
                    buf_data[j] = (src_b[j] == 0x80u) ? 0x00u : src_b[j];
                }
            }
            if (d->scale_bytes > 0ULL) {
                st = fp8_rescale_buffer(d->scale_mode, (const uint8_t *)scales,
                                        (size_t)d->scale_bytes, need_fn_to_fnuz, buf_sc);
                if (st != SIOQ_OK) {
                    free(buf_data);
                    free(buf_sc);
                    goto fail;
                }
            }
            if (need_fn_to_fnuz) touched_cdna3_fp8 = true;
            st = sioq_writer_add_tensor(w, &out_d, buf_data, (size_t)d->data_bytes,
                                        buf_sc, (size_t)d->scale_bytes,
                                        aux, (size_t)d->aux_bytes);
            free(buf_data);
            free(buf_sc);
            if (st != SIOQ_OK) goto fail;
        } else if (need_fp6_pack || need_fp6_unpack) {
            uint8_t *buf_data = (uint8_t *)malloc((size_t)d->data_bytes);
            if (!buf_data) {
                st = SIOQ_ERR_OOM;
                goto fail;
            }
            st = need_fp6_pack
                ? sioq_fp6_pack_split_4_2((const uint8_t *)data, d->rows, d->cols, buf_data)
                : sioq_fp6_unpack_split_4_2((const uint8_t *)data, d->rows, d->cols, buf_data);
            if (st != SIOQ_OK) {
                free(buf_data);
                goto fail;
            }
            if (need_fp6_pack) touched_fp6_split = true;
            st = sioq_writer_add_tensor(w, &out_d, buf_data, (size_t)d->data_bytes,
                                        scales, (size_t)d->scale_bytes,
                                        aux, (size_t)d->aux_bytes);
            free(buf_data);
            if (st != SIOQ_OK) goto fail;
        } else {
            if (fp6_geom_ok && src_is_fp6_split && dst_wants_fp6_split) {
                touched_fp6_split = true;
            }
            st = sioq_writer_add_tensor(w, &out_d, data, (size_t)d->data_bytes,
                                        scales, (size_t)d->scale_bytes,
                                        aux, (size_t)d->aux_bytes);
            if (st != SIOQ_OK) goto fail;
        }
    }

    if (touched_cdna3_fp8 || (src_is_cdna3_fnuz && dst_is_cdna3)) {
        abi_flags |= SIOQ_ABI_FLAG_CDNA3_FNUZ;
    }
    if (touched_fp6_split) {
        abi_flags |= SIOQ_ABI_FLAG_FP6_SPLIT_4_2;
    }
    st = sioq_writer_set_tile_geometry(w, w->tile_m, w->tile_n, w->tile_k, abi_flags);
    if (st != SIOQ_OK) goto fail;

    st = sioq_writer_finalize(w);
    sioq_writer_close(w);
    w = NULL;
    if (st != SIOQ_OK) goto fail;

    /* v0.9.6: Cryptographically recompute & verify destination weights_sha256 == source digest (fail-closed!) */
    {
        sioq_reader_t *dst_r = NULL;
        st = sioq_reader_open(dst_dir, &dst_r);
        if (st != SIOQ_OK) goto fail;
        st = sioq_reader_verify_all(dst_r);
        if (st == SIOQ_OK) {
            uint8_t dst_digest[32];
            st = sioq_compute_weights_sha256(dst_r, dst_digest);
            if (st == SIOQ_OK && memcmp(dst_digest, digest, 32u) != 0) {
                st = SIOQ_ERR_BAD_CRC;
            }
        }
        sioq_reader_close(dst_r);
    }

fail:
    if (w) sioq_writer_close(w);
    sioq_reader_close(r);
    return st;
}

void sioq_reader_close(sioq_reader_t *r) {
    if (!r) return;
    for (uint32_t s = 0; s < r->shard_count; s++) {
        if (r->shards[s].base && r->shards[s].base != MAP_FAILED && r->shards[s].size > 0ULL) {
            munmap(r->shards[s].base, (size_t)r->shards[s].size);
        }
    }
    free(r);
}

/* =========================================================================
 * v0.9.1 Scale-Only Calibration Sidecar Overlay ("SIOQSC01", .sioq-scales)
 * ========================================================================= */

struct sioq_scale_overlay {
    void                        *base;
    size_t                       size;
    sioq_scale_overlay_header_t  hdr;
    const sioq_scale_overlay_entry_t *entries;
};

bool sioq_scale_buffer_is_finite(sioq_scale_dtype_t dtype,
                                 const void *buf,
                                 size_t bytes) {
    if (!buf || bytes == 0u) return false;
    const uint8_t *p = (const uint8_t *)buf;
    switch (dtype) {
        case SIOQ_SCALE_DTYPE_RAW:
            return true;
        case SIOQ_SCALE_DTYPE_FP16:
            if ((bytes & 1u) != 0u) return false;
            for (size_t i = 0u; i < bytes; i += 2u) {
                const uint16_t h = (uint16_t)p[i] | ((uint16_t)p[i + 1u] << 8u);
                if ((h & 0x7C00u) == 0x7C00u) return false;
            }
            return true;
        case SIOQ_SCALE_DTYPE_BF16:
            if ((bytes & 1u) != 0u) return false;
            for (size_t i = 0u; i < bytes; i += 2u) {
                const uint16_t b = (uint16_t)p[i] | ((uint16_t)p[i + 1u] << 8u);
                if ((b & 0x7F80u) == 0x7F80u) return false;
            }
            return true;
        case SIOQ_SCALE_DTYPE_FP32:
            if ((bytes & 3u) != 0u) return false;
            for (size_t i = 0u; i < bytes; i += 4u) {
                uint32_t u = (uint32_t)p[i] |
                             ((uint32_t)p[i + 1u] << 8u) |
                             ((uint32_t)p[i + 2u] << 16u) |
                             ((uint32_t)p[i + 3u] << 24u);
                if ((u & 0x7F800000u) == 0x7F800000u) return false;
            }
            return true;
        case SIOQ_SCALE_DTYPE_E4M3:
            for (size_t i = 0u; i < bytes; ++i) {
                if ((p[i] & 0x7Fu) == 0x7Fu) return false; /* E4M3FN NaN */
            }
            return true;
        case SIOQ_SCALE_DTYPE_UE8M0:
            for (size_t i = 0u; i < bytes; ++i) {
                if (p[i] == 0xFFu) return false; /* UE8M0 NaN */
            }
            return true;
        default:
            return false;
    }
}

sioq_status_t sioq_scale_overlay_write(const char *path,
                                       const uint8_t target_weights_sha256[32],
                                       const uint8_t target_source_sha256[32],
                                       uint32_t flags,
                                       const sioq_scale_overlay_patch_t *patches,
                                       uint32_t patch_count) {
    if (!path || !target_weights_sha256 || !sha256_is_nonzero(target_weights_sha256)) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (patch_count == 0u || !patches) {
        return SIOQ_ERR_INVALID_ARG;
    }

    sioq_scale_overlay_entry_t *entries =
        (sioq_scale_overlay_entry_t *)calloc((size_t)patch_count, sizeof(*entries));
    if (!entries) return SIOQ_ERR_OOM;

    const uint64_t entry_table_off = (uint64_t)sizeof(sioq_scale_overlay_header_t);
    const uint64_t entry_table_bytes = (uint64_t)patch_count * (uint64_t)sizeof(sioq_scale_overlay_entry_t);
    const uint64_t payload_off = sioq_align_up(entry_table_off + entry_table_bytes, SIOQ_SCALE_OVERLAY_ALIGN);
    uint64_t cur_off = payload_off;

    for (uint32_t i = 0u; i < patch_count; ++i) {
        const sioq_scale_overlay_patch_t *pt = &patches[i];
        if (!pt->name || pt->name[0] == '\0' || strlen(pt->name) >= SIOQ_MAX_NAME_LEN) {
            free(entries);
            return SIOQ_ERR_INVALID_ARG;
        }
        if (pt->expected_tier == (uint32_t)SIOQ_TIER_AUX_BLOB ||
            pt->expected_tier > SIOQ_TIER_MAX ||
            pt->expected_scale_mode > SIOQ_SCALE_MAX ||
            (uint32_t)pt->scale_dtype > SIOQ_SCALE_DTYPE_MAX ||
            !pt->scales || pt->scale_bytes == 0u) {
            free(entries);
            return SIOQ_ERR_INVALID_ARG;
        }
        if (!sioq_scale_buffer_is_finite(pt->scale_dtype, pt->scales, pt->scale_bytes)) {
            free(entries);
            return SIOQ_ERR_INVALID_ARG;
        }
        /* Reject duplicate tensor names */
        for (uint32_t j = 0u; j < i; ++j) {
            if (strcmp(entries[j].name, pt->name) == 0) {
                free(entries);
                return SIOQ_ERR_INVALID_ARG;
            }
        }
        cur_off = sioq_align_up(cur_off, SIOQ_SCALE_OVERLAY_ENTRY_ALIGN);
        if (cur_off == ~0ULL || (uint64_t)pt->scale_bytes > (~0ULL) - cur_off) {
            free(entries);
            return SIOQ_ERR_OVERFLOW;
        }
        sioq_scale_overlay_entry_t *e = &entries[i];
        strncpy(e->name, pt->name, SIOQ_MAX_NAME_LEN - 1u);
        e->expected_tier = pt->expected_tier;
        e->expected_scale_mode = pt->expected_scale_mode;
        e->scale_dtype = (uint32_t)pt->scale_dtype;
        e->expected_base_scale_crc32 = pt->expected_base_scale_crc32;
        e->data_offset = cur_off;
        e->data_bytes = (uint64_t)pt->scale_bytes;
        e->payload_crc32 = sioq_crc32c(pt->scales, pt->scale_bytes, 0u);
        e->flags = 0u;
        cur_off += (uint64_t)pt->scale_bytes;
    }

    const uint64_t total_size = sioq_align_up(cur_off, SIOQ_SCALE_OVERLAY_ENTRY_ALIGN);
    sioq_scale_overlay_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = SIOQ_SCALE_OVERLAY_MAGIC;
    hdr.version_major = SIOQ_VERSION_MAJOR;
    hdr.version_minor = SIOQ_VERSION_MINOR;
    hdr.header_bytes = (uint32_t)sizeof(hdr);
    hdr.entry_count = patch_count;
    hdr.flags = flags;
    hdr.entry_table_offset = entry_table_off;
    hdr.payload_offset = payload_off;
    hdr.payload_bytes = total_size - payload_off;
    memcpy(hdr.target_weights_sha256, target_weights_sha256, 32u);
    if (target_source_sha256) {
        memcpy(hdr.target_source_sha256, target_source_sha256, 32u);
    }
    hdr.header_crc32 = 0u;
    hdr.header_crc32 = sioq_crc32c(&hdr, sizeof(hdr), 0u);

    char tmp_path[1024];
    int n = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%ld", path, (long)getpid());
    if (n <= 0 || (size_t)n >= sizeof(tmp_path)) {
        free(entries);
        return SIOQ_ERR_INVALID_ARG;
    }

    int fd = open(tmp_path, O_CREAT | O_TRUNC | O_RDWR, 0644);
    if (fd < 0) {
        free(entries);
        return SIOQ_ERR_IO;
    }

    sioq_status_t st = SIOQ_OK;
    if (ftruncate(fd, (off_t)total_size) != 0) {
        st = SIOQ_ERR_IO;
        goto cleanup;
    }
    if (write_all_at(fd, 0ULL, &hdr, sizeof(hdr)) != SIOQ_OK ||
        write_all_at(fd, entry_table_off, entries, (size_t)entry_table_bytes) != SIOQ_OK) {
        st = SIOQ_ERR_IO;
        goto cleanup;
    }
    for (uint32_t i = 0u; i < patch_count; ++i) {
        if (write_all_at(fd, entries[i].data_offset, patches[i].scales, patches[i].scale_bytes) != SIOQ_OK) {
            st = SIOQ_ERR_IO;
            goto cleanup;
        }
    }
    if (fsync(fd) != 0) {
        st = SIOQ_ERR_IO;
        goto cleanup;
    }
    close(fd);
    fd = -1;
    if (rename(tmp_path, path) != 0) {
        unlink(tmp_path);
        st = SIOQ_ERR_IO;
    }

cleanup:
    if (fd >= 0) {
        close(fd);
        unlink(tmp_path);
    }
    free(entries);
    return st;
}

sioq_status_t sioq_scale_overlay_open(const char *path,
                                      sioq_scale_overlay_t **out_overlay) {
    if (!path || !out_overlay) return SIOQ_ERR_INVALID_ARG;
    *out_overlay = NULL;

    int fd = open(path, O_RDONLY);
    if (fd < 0) return SIOQ_ERR_IO;
    struct stat sb;
    if (fstat(fd, &sb) != 0 || sb.st_size < (off_t)sizeof(sioq_scale_overlay_header_t)) {
        close(fd);
        return SIOQ_ERR_BAD_MAGIC;
    }
    const size_t fsize = (size_t)sb.st_size;
    void *base = mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (base == MAP_FAILED) return SIOQ_ERR_IO;

    sioq_scale_overlay_header_t hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if (hdr.magic != SIOQ_SCALE_OVERLAY_MAGIC ||
        hdr.header_bytes != (uint32_t)sizeof(hdr) ||
        hdr.entry_count == 0u ||
        !sha256_is_nonzero(hdr.target_weights_sha256)) {
        munmap(base, fsize);
        return SIOQ_ERR_BAD_MAGIC;
    }
    const uint32_t stored_crc = hdr.header_crc32;
    hdr.header_crc32 = 0u;
    if (sioq_crc32c(&hdr, sizeof(hdr), 0u) != stored_crc) {
        munmap(base, fsize);
        return SIOQ_ERR_BAD_CRC;
    }
    hdr.header_crc32 = stored_crc;

    const uint64_t tbl_bytes = (uint64_t)hdr.entry_count * (uint64_t)sizeof(sioq_scale_overlay_entry_t);
    if (hdr.entry_table_offset < (uint64_t)sizeof(hdr) ||
        hdr.entry_table_offset > (uint64_t)fsize ||
        tbl_bytes > (uint64_t)fsize - hdr.entry_table_offset ||
        hdr.payload_offset < hdr.entry_table_offset + tbl_bytes ||
        (hdr.payload_offset & (SIOQ_SCALE_OVERLAY_ALIGN - 1ULL)) != 0ULL ||
        hdr.payload_offset > (uint64_t)fsize ||
        hdr.payload_bytes > (uint64_t)fsize - hdr.payload_offset) {
        munmap(base, fsize);
        return SIOQ_ERR_INVALID_ARG;
    }

    const sioq_scale_overlay_entry_t *entries =
        (const sioq_scale_overlay_entry_t *)((const uint8_t *)base + hdr.entry_table_offset);

    for (uint32_t i = 0u; i < hdr.entry_count; ++i) {
        sioq_scale_overlay_entry_t e;
        memcpy(&e, &entries[i], sizeof(e));
        if (e.name[0] == '\0' || e.name[SIOQ_MAX_NAME_LEN - 1u] != '\0' ||
            e.expected_tier == (uint32_t)SIOQ_TIER_AUX_BLOB ||
            e.expected_tier > SIOQ_TIER_MAX ||
            e.expected_scale_mode > SIOQ_SCALE_MAX ||
            e.scale_dtype > SIOQ_SCALE_DTYPE_MAX ||
            e.data_bytes == 0ULL ||
            (e.data_offset & (SIOQ_SCALE_OVERLAY_ENTRY_ALIGN - 1ULL)) != 0ULL ||
            e.data_offset < hdr.payload_offset ||
            e.data_offset > (uint64_t)fsize ||
            e.data_bytes > (uint64_t)fsize - e.data_offset) {
            munmap(base, fsize);
            return SIOQ_ERR_INVALID_ARG;
        }
        for (uint32_t j = 0u; j < i; ++j) {
            sioq_scale_overlay_entry_t prev;
            memcpy(&prev, &entries[j], sizeof(prev));
            if (strcmp(prev.name, e.name) == 0) {
                munmap(base, fsize);
                return SIOQ_ERR_INVALID_ARG;
            }
        }
        const void *p = (const uint8_t *)base + e.data_offset;
        if (sioq_crc32c(p, (size_t)e.data_bytes, 0u) != e.payload_crc32) {
            munmap(base, fsize);
            return SIOQ_ERR_BAD_CRC;
        }
        if (!sioq_scale_buffer_is_finite((sioq_scale_dtype_t)e.scale_dtype, p, (size_t)e.data_bytes)) {
            munmap(base, fsize);
            return SIOQ_ERR_INVALID_ARG;
        }
    }

    sioq_scale_overlay_t *ov = (sioq_scale_overlay_t *)calloc(1u, sizeof(*ov));
    if (!ov) {
        munmap(base, fsize);
        return SIOQ_ERR_OOM;
    }
    ov->base = base;
    ov->size = fsize;
    ov->hdr = hdr;
    ov->entries = entries;
    *out_overlay = ov;
    return SIOQ_OK;
}

uint32_t sioq_scale_overlay_entry_count(const sioq_scale_overlay_t *ov) {
    return ov ? ov->hdr.entry_count : 0u;
}

const sioq_scale_overlay_entry_t *sioq_scale_overlay_entry_at(const sioq_scale_overlay_t *ov,
                                                              uint32_t idx) {
    if (!ov || idx >= ov->hdr.entry_count) return NULL;
    return &ov->entries[idx];
}

const sioq_scale_overlay_entry_t *sioq_scale_overlay_find(const sioq_scale_overlay_t *ov,
                                                          const char *name) {
    if (!ov || !name) return NULL;
    for (uint32_t i = 0u; i < ov->hdr.entry_count; ++i) {
        if (strncmp(ov->entries[i].name, name, SIOQ_MAX_NAME_LEN) == 0) {
            return &ov->entries[i];
        }
    }
    return NULL;
}

bool sioq_scale_overlay_target_weights_sha256(const sioq_scale_overlay_t *ov,
                                              uint8_t out_sha256[32]) {
    if (!ov) {
        if (out_sha256) memset(out_sha256, 0, 32u);
        return false;
    }
    if (out_sha256) memcpy(out_sha256, ov->hdr.target_weights_sha256, 32u);
    return sha256_is_nonzero(ov->hdr.target_weights_sha256);
}

sioq_status_t sioq_scale_overlay_validate_against(const sioq_scale_overlay_t *ov,
                                                  const sioq_reader_t *base) {
    if (!ov || !base) return SIOQ_ERR_INVALID_ARG;

    /* 1. Verify cryptographic binding to base container's weights_sha256 */
    uint8_t base_wsha[32];
    if (!sioq_reader_weights_sha256(base, base_wsha)) {
        sioq_status_t st = sioq_compute_weights_sha256(base, base_wsha);
        if (st != SIOQ_OK) return st;
    }
    if (memcmp(ov->hdr.target_weights_sha256, base_wsha, 32u) != 0) {
        return SIOQ_ERR_KEY_MISMATCH;
    }
    if (sha256_is_nonzero(ov->hdr.target_source_sha256)) {
        uint8_t base_ssha[32];
        if (!sioq_reader_source_sha256(base, base_ssha) ||
            memcmp(ov->hdr.target_source_sha256, base_ssha, 32u) != 0) {
            return SIOQ_ERR_KEY_MISMATCH;
        }
    }

    /* 2. Optionally verify full base container CRC32C */
    if ((ov->hdr.flags & SIOQ_SCALE_OVERLAY_FLAG_REQUIRE_BASE_CRC) != 0u) {
        sioq_status_t st = sioq_reader_verify_all(base);
        if (st != SIOQ_OK) return st;
    }

    /* 3. Verify every patched entry against base descriptor + base tensor CRC32C */
    for (uint32_t i = 0u; i < ov->hdr.entry_count; ++i) {
        sioq_scale_overlay_entry_t e;
        memcpy(&e, &ov->entries[i], sizeof(e));
        const sioq_tensor_desc_t *d = sioq_reader_find_tensor(base, e.name);
        if (!d) return SIOQ_ERR_NOT_FOUND;
        if (d->tier == (uint32_t)SIOQ_TIER_AUX_BLOB) return SIOQ_ERR_UNSUPPORTED;
        if (d->tier != e.expected_tier ||
            d->scale_mode != e.expected_scale_mode ||
            d->scale_bytes == 0ULL ||
            d->scale_bytes != e.data_bytes) {
            return SIOQ_ERR_INVALID_ARG;
        }

        const void *b_data = NULL, *b_scales = NULL, *b_aux = NULL;
        sioq_status_t st = sioq_reader_tensor_views(base, d, &b_data, &b_scales, &b_aux);
        if (st != SIOQ_OK) return st;

        /* Base tensor payload CRC32C MUST pass before substituting scales */
        uint32_t base_crc = 0u;
        if (d->data_bytes > 0ULL) base_crc = sioq_crc32c(b_data, (size_t)d->data_bytes, base_crc);
        if (d->scale_bytes > 0ULL) base_crc = sioq_crc32c(b_scales, (size_t)d->scale_bytes, base_crc);
        if (d->aux_bytes > 0ULL) base_crc = sioq_crc32c(b_aux, (size_t)d->aux_bytes, base_crc);
        if (base_crc != d->payload_crc32) return SIOQ_ERR_BAD_CRC;

        if (e.expected_base_scale_crc32 != 0u) {
            if (sioq_crc32c(b_scales, (size_t)d->scale_bytes, 0u) != e.expected_base_scale_crc32) {
                return SIOQ_ERR_BAD_CRC;
            }
        }

        /* For composite HI4 / HSQ4 / ROW_U4_G128 scales=[super_f16 | sub_u4/u2], enforce finite FP16 super-scales */
        const void *ov_scales = (const uint8_t *)ov->base + e.data_offset;
        if ((d->tier == (uint32_t)SIOQ_TIER_HI4 ||
             d->tier == (uint32_t)SIOQ_TIER_HSQ4 ||
             ((d->tier == (uint32_t)SIOQ_TIER_TRELLIS_I8 || d->tier == (uint32_t)SIOQ_TIER_SLAB_TRELLIS_I8) &&
              d->scale_mode == (uint32_t)SIOQ_SCALE_TRELLIS_ROW_U4_G128)) &&
            e.scale_dtype == (uint32_t)SIOQ_SCALE_DTYPE_RAW) {
            const uint64_t need_super = (d->tier == (uint32_t)SIOQ_TIER_HSQ4 ||
                                         d->tier == (uint32_t)SIOQ_TIER_TRELLIS_I8 ||
                                         d->tier == (uint32_t)SIOQ_TIER_SLAB_TRELLIS_I8 ||
                                         d->scale_mode == (uint32_t)SIOQ_SCALE_HI4_ROW_U4 ||
                                         d->scale_mode == (uint32_t)SIOQ_SCALE_HI_ROW_F16)
                                            ? ((uint64_t)d->rows * 2ULL)
                                            : ((uint64_t)d->rows * (uint64_t)(d->cols >> 7u) * 2ULL);
            if (need_super > e.data_bytes ||
                !sioq_scale_buffer_is_finite(SIOQ_SCALE_DTYPE_FP16, ov_scales, (size_t)need_super)) {
                return SIOQ_ERR_INVALID_ARG;
            }
        }
    }
    return SIOQ_OK;
}

sioq_status_t sioq_reader_tensor_views_healed(const sioq_reader_t *r,
                                              const sioq_scale_overlay_t *ov,
                                              const sioq_tensor_desc_t *desc,
                                              const void **out_data,
                                              const void **out_scales,
                                              const void **out_aux) {
    sioq_status_t st = sioq_reader_tensor_views(r, desc, out_data, out_scales, out_aux);
    if (st != SIOQ_OK || !ov || !out_scales) return st;

    const sioq_scale_overlay_entry_t *e = sioq_scale_overlay_find(ov, desc->name);
    if (!e) return SIOQ_OK;

    if (desc->tier == (uint32_t)SIOQ_TIER_AUX_BLOB ||
        desc->tier != e->expected_tier ||
        desc->scale_mode != e->expected_scale_mode ||
        desc->scale_bytes != e->data_bytes) {
        return SIOQ_ERR_INVALID_ARG;
    }
    *out_scales = (const uint8_t *)ov->base + e->data_offset;
    return SIOQ_OK;
}

void sioq_scale_overlay_close(sioq_scale_overlay_t *ov) {
    if (!ov) return;
    if (ov->base && ov->base != MAP_FAILED && ov->size > 0u) {
        munmap(ov->base, ov->size);
    }
    free(ov);
}

sioq_status_t sioq_hi_companion_validate(const void *buf,
                                         size_t file_size,
                                         const uint8_t *expected_base_weights_sha256,
                                         sioq_hi_companion_header_t *out_hdr) {
    if (!buf || file_size < sizeof(sioq_hi_companion_header_t)) {
        return SIOQ_ERR_INVALID_ARG;
    }
    sioq_hi_companion_header_t hdr;
    memcpy(&hdr, buf, sizeof(hdr));

    if (hdr.magic != SIOQ_HI_COMPANION_MAGIC) return SIOQ_ERR_BAD_MAGIC;
    if (hdr.version_major != SIOQ_HI_HEADER_VERSION || hdr.header_bytes != (uint32_t)sizeof(hdr)) {
        return SIOQ_ERR_UNSUPPORTED;
    }
    if ((hdr.flags & SIOQ_HI_FLAG_SEALED) == 0u) return SIOQ_ERR_INVALID_ARG;

    const uint32_t stored_crc = hdr.header_crc32;
    hdr.header_crc32 = 0u;
    if (sioq_crc32c(&hdr, sizeof(hdr), 0u) != stored_crc) {
        return SIOQ_ERR_BAD_CRC;
    }
    hdr.header_crc32 = stored_crc;

    if (hdr.file_bytes != (uint64_t)file_size) return SIOQ_ERR_INVALID_ARG;
    if (hdr.payload_align_bytes < SIOQ_HI_ALIGN_UNIVERSAL ||
        (hdr.payload_align_bytes & (hdr.payload_align_bytes - 1u)) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (hdr.companion_kind > SIOQ_HI_KIND_MAX) return SIOQ_ERR_UNSUPPORTED;
    if (!sioq_tier_supported_by_version(hdr.hot_tier, SIOQ_VERSION_MAJOR_V9) ||
        !sioq_tier_supported_by_version(hdr.cold_tier, SIOQ_VERSION_MAJOR_V9)) {
        return SIOQ_ERR_UNSUPPORTED;
    }
    if (hdr.num_model_layers == 0u || hdr.num_moe_layers == 0u ||
        hdr.num_moe_layers > hdr.num_model_layers || hdr.num_experts == 0u ||
        hdr.hidden_dim == 0u || hdr.moe_inter_dim == 0u ||
        hdr.sub_n_cols == 0u || hdr.sub_n_cols > hdr.moe_inter_dim) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if ((hdr.flags & SIOQ_HI_FLAG_HAS_LAYER_MAP) == 0u &&
        (uint64_t)hdr.first_moe_layer + (uint64_t)hdr.num_moe_layers > (uint64_t)hdr.num_model_layers) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (!sha256_is_nonzero(hdr.target_weights_sha256)) return SIOQ_ERR_INVALID_ARG;
    if (expected_base_weights_sha256 &&
        memcmp(hdr.target_weights_sha256, expected_base_weights_sha256, 32u) != 0) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (hdr.expert_stride == 0ULL || (hdr.expert_stride & ((uint64_t)hdr.payload_align_bytes - 1ULL)) != 0ULL) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (hdr.up_bytes > hdr.expert_stride || hdr.dn_bytes > hdr.expert_stride - hdr.up_bytes) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (hdr.payload_offset < sizeof(hdr) ||
        (hdr.payload_offset & ((uint64_t)hdr.payload_align_bytes - 1ULL)) != 0ULL ||
        hdr.payload_offset > hdr.file_bytes) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint64_t total_records = (uint64_t)hdr.num_moe_layers * (uint64_t)hdr.num_experts;
    if (total_records == 0ULL || total_records > (hdr.file_bytes - hdr.payload_offset) / hdr.expert_stride) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if ((hdr.flags & SIOQ_HI_FLAG_HAS_LAYER_MAP) != 0u) {
        const uint64_t lm_bytes = (uint64_t)hdr.num_model_layers * 4ULL;
        if (hdr.layer_map_offset < sizeof(hdr) || (hdr.layer_map_offset & 63ULL) != 0ULL ||
            hdr.layer_map_offset > hdr.file_bytes || lm_bytes > hdr.file_bytes - hdr.layer_map_offset) {
            return SIOQ_ERR_INVALID_ARG;
        }
    }
    if ((hdr.flags & SIOQ_HI_FLAG_HAS_EXPERT_CRC32) != 0u) {
        const uint64_t crc_bytes = total_records * 4ULL;
        if (hdr.expert_crc_offset < sizeof(hdr) || (hdr.expert_crc_offset & 63ULL) != 0ULL ||
            hdr.expert_crc_offset > hdr.file_bytes || crc_bytes > hdr.file_bytes - hdr.expert_crc_offset) {
            return SIOQ_ERR_INVALID_ARG;
        }
    }
    if (out_hdr) *out_hdr = hdr;
    return SIOQ_OK;
}

static bool fp32_is_finite_nonneg(float v) {
    uint32_t u = 0u;
    memcpy(&u, &v, 4u);
    if ((u & 0x7F800000u) == 0x7F800000u) return false; /* NaN or Inf */
    return v >= 0.0f;
}

bool sioq_expert_sens_validate(const void *blob,
                               size_t blob_bytes,
                               sioq_expert_sens_header_t *out_hdr) {
    if (!blob || blob_bytes < sizeof(sioq_expert_sens_header_t)) return false;
    sioq_expert_sens_header_t hdr;
    memcpy(&hdr, blob, sizeof(hdr));
    if (hdr.magic != SIOQ_SENS_MAGIC || hdr.version != SIOQ_SENS_HEADER_VERSION) return false;
    if (hdr.metric_id != SIOQ_SENS_METRIC_EB_HESSIAN && hdr.metric_id != SIOQ_SENS_METRIC_LAYER_ONLY) return false;
    if (hdr.num_model_layers == 0u || hdr.num_experts == 0u) return false;
    if (!fp32_is_finite_nonneg(hdr.shrinkage_kappa)) return false;

    const uint32_t stored = hdr.header_crc32;
    hdr.header_crc32 = 0u;
    if (sioq_crc32c(&hdr, sizeof(hdr), 0u) != stored) return false;
    hdr.header_crc32 = stored;

    if (hdr.data_offset < sizeof(hdr) || (hdr.data_offset & 63ULL) != 0ULL ||
        hdr.data_offset > (uint64_t)blob_bytes) {
        return false;
    }
    const uint64_t n_floats = (uint64_t)hdr.num_model_layers +
                              (uint64_t)hdr.num_model_layers * (uint64_t)hdr.num_experts;
    const uint64_t need_bytes = n_floats * 4ULL;
    if (need_bytes > (uint64_t)blob_bytes - hdr.data_offset) return false;

    const uint8_t *p = (const uint8_t *)blob + hdr.data_offset;
    for (uint64_t i = 0ULL; i < n_floats; ++i) {
        float v = 0.0f;
        memcpy(&v, p + i * 4ULL, 4u);
        if (!fp32_is_finite_nonneg(v)) return false;
    }
    if (out_hdr) *out_hdr = hdr;
    return true;
}

/* =========================================================================
 * SiOQ v0.9.7 CVQ W5: Fail-Closed SIOQ_TIER_SLAB_TRELLIS_I8 Validator
 * ========================================================================= */

sioq_status_t sioq_slab_trellis_validate(const sioq_slab_desc_t *slabs,
                                         uint32_t num_slabs,
                                         uint32_t rows,
                                         uint32_t cols,
                                         uint64_t data_bytes) {
    if (!slabs || num_slabs == 0u || rows == 0u || cols == 0u ||
        (rows & 127u) != 0u || (cols & 127u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (num_slabs != (rows >> 7u)) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint64_t nb = (uint64_t)(cols >> 7u);
    uint64_t prev_end = 0ULL;
    bool monotonic = true;

    for (uint32_t s = 0u; s < num_slabs; ++s) {
        sioq_slab_desc_t sd;
        memcpy(&sd, &slabs[s], sizeof(sd));

        if (sd.rate_q4 < 8u || sd.rate_q4 > 16u) {
            return SIOQ_ERR_UNSUPPORTED;
        }
        const size_t grp_b = sioq_ring128_group_bytes((sioq_rate_q4_t)sd.rate_q4);
        if (grp_b == 0u) {
            return SIOQ_ERR_UNSUPPORTED;
        }
        if (!sioq_codebook_is_trellis((uint32_t)sd.codebook)) {
            return SIOQ_ERR_UNSUPPORTED;
        }
        /* Exact byte length of one 128-row slab: 4 * nb * grp_b (identical for stripe32 & row_contig) */
        uint64_t tmp = 0ULL, exp_bytes = 0ULL;
        if (!sioq_mul_u64_checked(4ULL, nb, &tmp) ||
            !sioq_mul_u64_checked(tmp, (uint64_t)grp_b, &exp_bytes) ||
            exp_bytes > (uint64_t)UINT32_MAX) {
            return SIOQ_ERR_OVERFLOW;
        }
        if ((uint64_t)sd.data_bytes != exp_bytes) {
            return SIOQ_ERR_INVALID_ARG;
        }
        if ((sd.data_rel_off & (SIOQ_STRIPE_ALIGN - 1ULL)) != 0ULL) {
            return SIOQ_ERR_INVALID_ARG;
        }
        if (sd.data_rel_off > data_bytes || (uint64_t)sd.data_bytes > data_bytes - sd.data_rel_off) {
            return SIOQ_ERR_INVALID_ARG;
        }
        if (s > 0u && sd.data_rel_off < prev_end) {
            monotonic = false;
        }
        prev_end = sd.data_rel_off + (uint64_t)sd.data_bytes;
    }

    /* If slabs are not strictly ascending non-overlapping, check pairwise non-overlap */
    if (!monotonic) {
        for (uint32_t i = 0u; i < num_slabs; ++i) {
            sioq_slab_desc_t si;
            memcpy(&si, &slabs[i], sizeof(si));
            const uint64_t a0 = si.data_rel_off;
            const uint64_t a1 = a0 + (uint64_t)si.data_bytes;
            for (uint32_t j = 0u; j < i; ++j) {
                sioq_slab_desc_t sj;
                memcpy(&sj, &slabs[j], sizeof(sj));
                const uint64_t b0 = sj.data_rel_off;
                const uint64_t b1 = b0 + (uint64_t)sj.data_bytes;
                if (a0 < b1 && b0 < a1) {
                    return SIOQ_ERR_INVALID_ARG;
                }
            }
        }
    }
    return SIOQ_OK;
}

/* =========================================================================
 * SiOQ v0.9.7 Curvature W6: Optional KV Channel Mean AUX_BLOB ("SIQKVMN1")
 * ========================================================================= */

static bool kv_mean_payload_bytes(uint32_t dtype,
                                  uint32_t num_layers,
                                  uint32_t num_kv_heads,
                                  uint32_t head_dim,
                                  uint32_t flags,
                                  uint64_t *out_one_bytes,
                                  uint64_t *out_total_bytes) {
    uint64_t elem_b = 0ULL;
    if (dtype == SIOQ_KV_MEAN_DTYPE_FP16) elem_b = 2ULL;
    else if (dtype == SIOQ_KV_MEAN_DTYPE_FP32) elem_b = 4ULL;
    else return false;

    if (num_layers == 0u || num_kv_heads == 0u || head_dim == 0u) return false;
    if ((flags & ~SIOQ_KV_MEAN_FLAGS_KNOWN) != 0u || (flags & SIOQ_KV_MEAN_FLAGS_KNOWN) == 0u) {
        return false;
    }

    uint64_t lh = 0ULL, lhd = 0ULL, one_b = 0ULL;
    if (!sioq_mul_u64_checked((uint64_t)num_layers, (uint64_t)num_kv_heads, &lh) ||
        !sioq_mul_u64_checked(lh, (uint64_t)head_dim, &lhd) ||
        !sioq_mul_u64_checked(lhd, elem_b, &one_b)) {
        return false;
    }
    const uint64_t n_vecs = ((flags & SIOQ_KV_MEAN_FLAG_HAS_MU_K) ? 1ULL : 0ULL) +
                            ((flags & SIOQ_KV_MEAN_FLAG_HAS_MU_V) ? 1ULL : 0ULL);
    uint64_t total_b = 0ULL;
    if (!sioq_mul_u64_checked(one_b, n_vecs, &total_b)) return false;

    if (out_one_bytes) *out_one_bytes = one_b;
    if (out_total_bytes) *out_total_bytes = total_b;
    return true;
}

sioq_status_t sioq_kv_channel_mean_pack(uint32_t dtype,
                                        uint32_t num_layers,
                                        uint32_t num_kv_heads,
                                        uint32_t head_dim,
                                        const void *mu_k,
                                        const void *mu_v,
                                        void *out_blob,
                                        size_t out_cap,
                                        size_t *out_bytes) {
    if (!out_blob || (!mu_k && !mu_v)) return SIOQ_ERR_INVALID_ARG;
    const uint32_t flags = (mu_k ? SIOQ_KV_MEAN_FLAG_HAS_MU_K : 0u) |
                           (mu_v ? SIOQ_KV_MEAN_FLAG_HAS_MU_V : 0u);
    uint64_t one_b = 0ULL, payload_b = 0ULL;
    if (!kv_mean_payload_bytes(dtype, num_layers, num_kv_heads, head_dim, flags, &one_b, &payload_b)) {
        return SIOQ_ERR_INVALID_ARG;
    }
    const uint64_t data_off = (uint64_t)sizeof(sioq_kv_channel_mean_header_t); /* 64 B, 64B-aligned */
    if (payload_b > (~0ULL) - data_off) return SIOQ_ERR_OVERFLOW;
    const uint64_t total_b = data_off + payload_b;
    if (total_b > (uint64_t)out_cap) return SIOQ_ERR_INVALID_ARG;

    const sioq_scale_dtype_t sd = (dtype == SIOQ_KV_MEAN_DTYPE_FP16)
                                      ? SIOQ_SCALE_DTYPE_FP16
                                      : SIOQ_SCALE_DTYPE_FP32;
    if (mu_k && !sioq_scale_buffer_is_finite(sd, mu_k, (size_t)one_b)) return SIOQ_ERR_INVALID_ARG;
    if (mu_v && !sioq_scale_buffer_is_finite(sd, mu_v, (size_t)one_b)) return SIOQ_ERR_INVALID_ARG;

    uint8_t *dst = (uint8_t *)out_blob;
    uint8_t *p = dst + data_off;
    if (mu_k) {
        memcpy(p, mu_k, (size_t)one_b);
        p += one_b;
    }
    if (mu_v) {
        memcpy(p, mu_v, (size_t)one_b);
    }

    sioq_kv_channel_mean_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = SIOQ_KV_MEAN_MAGIC;
    hdr.version = SIOQ_KV_MEAN_HEADER_VERSION;
    hdr.dtype = dtype;
    hdr.num_layers = num_layers;
    hdr.num_kv_heads = num_kv_heads;
    hdr.head_dim = head_dim;
    hdr.flags = flags;
    hdr.data_offset = data_off;
    hdr.payload_crc32 = sioq_crc32c(dst + data_off, (size_t)payload_b, 0u);
    hdr.header_crc32 = 0u;
    hdr.header_crc32 = sioq_crc32c(&hdr, sizeof(hdr), 0u);
    memcpy(dst, &hdr, sizeof(hdr));
    if (out_bytes) *out_bytes = (size_t)total_b;
    return SIOQ_OK;
}

bool sioq_kv_channel_mean_validate(const void *blob,
                                   size_t blob_bytes,
                                   sioq_kv_channel_mean_header_t *out_hdr) {
    if (!blob || blob_bytes < sizeof(sioq_kv_channel_mean_header_t)) return false;
    sioq_kv_channel_mean_header_t hdr;
    memcpy(&hdr, blob, sizeof(hdr));
    if (hdr.magic != SIOQ_KV_MEAN_MAGIC || hdr.version != SIOQ_KV_MEAN_HEADER_VERSION) return false;

    const uint32_t stored_hdr_crc = hdr.header_crc32;
    hdr.header_crc32 = 0u;
    if (sioq_crc32c(&hdr, sizeof(hdr), 0u) != stored_hdr_crc) return false;
    hdr.header_crc32 = stored_hdr_crc;

    uint64_t one_b = 0ULL, payload_b = 0ULL;
    if (!kv_mean_payload_bytes(hdr.dtype, hdr.num_layers, hdr.num_kv_heads, hdr.head_dim,
                               hdr.flags, &one_b, &payload_b)) {
        return false;
    }
    if (hdr.data_offset < (uint64_t)sizeof(hdr) || (hdr.data_offset & 63ULL) != 0ULL ||
        hdr.data_offset > (uint64_t)blob_bytes) {
        return false;
    }
    if (payload_b > (uint64_t)blob_bytes - hdr.data_offset) return false;

    const uint8_t *payload = (const uint8_t *)blob + hdr.data_offset;
    if (sioq_crc32c(payload, (size_t)payload_b, 0u) != hdr.payload_crc32) return false;

    const sioq_scale_dtype_t sd = (hdr.dtype == SIOQ_KV_MEAN_DTYPE_FP16)
                                      ? SIOQ_SCALE_DTYPE_FP16
                                      : SIOQ_SCALE_DTYPE_FP32;
    if (!sioq_scale_buffer_is_finite(sd, payload, (size_t)payload_b)) return false;

    if (out_hdr) *out_hdr = hdr;
    return true;
}
