#include "sioq_trellis.h"
#include "sioq_math.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define SIOQ_HAVE_NEON 1
#else
#define SIOQ_HAVE_NEON 0
#endif

/* =========================================================================
 * SIOQ v5 Trellis Quantizer (ring128 closed circular rings + 1-pass open)
 * ========================================================================= */

static bool trellis_rate_valid(sioq_rate_q4_t rate_q4) {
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
            return true;
        default:
            return false;
    }
}

static inline size_t trellis_group_bytes(sioq_rate_q4_t rate_q4) {
    /* 32 lanes * rate_q4 uint32 words/lane * 4 bytes/word */
    return (size_t)rate_q4 * 128u;
}

void sioq_rate_pattern(sioq_rate_q4_t rate_q4, uint8_t pat[4]) {
    if (!pat) return;
    switch (rate_q4) {
        case SIOQ_RATE_075: pat[0] = 0; pat[1] = 1; pat[2] = 1; pat[3] = 1; break;
        case SIOQ_RATE_100: pat[0] = 1; pat[1] = 1; pat[2] = 1; pat[3] = 1; break;
        case SIOQ_RATE_125: pat[0] = 1; pat[1] = 1; pat[2] = 1; pat[3] = 2; break;
        case SIOQ_RATE_150: pat[0] = 1; pat[1] = 2; pat[2] = 1; pat[3] = 2; break;
        case SIOQ_RATE_175: pat[0] = 1; pat[1] = 2; pat[2] = 2; pat[3] = 2; break;
        case SIOQ_RATE_200: pat[0] = 2; pat[1] = 2; pat[2] = 2; pat[3] = 2; break;
        case SIOQ_RATE_225: pat[0] = 2; pat[1] = 2; pat[2] = 2; pat[3] = 3; break;
        case SIOQ_RATE_250: pat[0] = 2; pat[1] = 3; pat[2] = 2; pat[3] = 3; break;
        case SIOQ_RATE_275: pat[0] = 2; pat[1] = 3; pat[2] = 3; pat[3] = 3; break;
        case SIOQ_RATE_300: pat[0] = 3; pat[1] = 3; pat[2] = 3; pat[3] = 3; break;
        case SIOQ_RATE_325: pat[0] = 3; pat[1] = 3; pat[2] = 3; pat[3] = 4; break;
        case SIOQ_RATE_350: pat[0] = 3; pat[1] = 4; pat[2] = 3; pat[3] = 4; break;
        case SIOQ_RATE_400: pat[0] = 4; pat[1] = 4; pat[2] = 4; pat[3] = 4; break;
        case SIOQ_RATE_500: pat[0] = 5; pat[1] = 5; pat[2] = 5; pat[3] = 5; break;
        default:            pat[0] = 0; pat[1] = 0; pat[2] = 0; pat[3] = 0; break;
    }
}

/* Pack 128 variable-width symbols into nw uint32 words.
 * - For closed ring128 (reverse_window=true): sym[t] is placed at rev_pos = total_bits - end_bit(t),
 *   so every step t's S_BITS-bit state s_t = ((s_{t-1} << k_t) | sym[t]) & S_MASK is literally
 *   a stateless contiguous S_BITS-bit window starting at rev_pos (with wd[nw] = wd[0] wrap) ->
 *   100% parallel zero-dependency GPU decode!
 * - For open_chain (reverse_window=false): sequential LSB-first packing for shift-register decode. */
static void pack_symbols_128(const uint8_t sym[128], const uint8_t pat[4],
                             uint32_t nw, bool reverse_window, uint32_t *out_words) {
    memset(out_words, 0, (size_t)nw * sizeof(uint32_t));
    const uint32_t total_bits = nw * 32u;
    uint32_t end_bit = 0;
    for (uint32_t t = 0; t < 128u; t++) {
        uint32_t k = pat[t & 3u];
        if (k == 0u) continue;
        uint32_t u = (uint32_t)sym[t] & ((1u << k) - 1u);
        uint32_t bit_pos = reverse_window ? (total_bits - (end_bit + k)) : end_bit;
        uint32_t widx = bit_pos >> 5;
        uint32_t boff = bit_pos & 31u;
        out_words[widx] |= (u << boff);
        if (boff + k > 32u) {
            out_words[widx + 1u] |= (u >> (32u - boff));
        }
        end_bit += k;
    }
}

static inline uint32_t read_bits(const uint32_t *words, uint32_t bit_pos, uint32_t k) {
    uint32_t widx = bit_pos >> 5;
    uint32_t boff = bit_pos & 31u;
    uint32_t val = words[widx] >> boff;
    if (boff + k > 32u) {
        val |= words[widx + 1u] << (32u - boff);
    }
    return val & ((1u << k) - 1u);
}

static inline uint32_t read_window_ring(const uint32_t *words, uint32_t nw,
                                        uint32_t bit_pos, uint32_t s_bits) {
    uint32_t widx = bit_pos >> 5;
    uint32_t boff = bit_pos & 31u;
    uint32_t w0 = words[widx];
    uint32_t val = w0 >> boff;
    if (boff + s_bits > 32u) {
        uint32_t w1 = words[(widx + 1u < nw) ? (widx + 1u) : 0u];
        val |= w1 << (32u - boff);
    }
    return val & ((1u << s_bits) - 1u);
}

/* Thread-local reusable Viterbi workspace to avoid per-call mmap/munmap overhead */
typedef struct {
    uint32_t cap_states;
    float   *cost0;
    float   *cost1;
    float   *min_c;
    uint8_t *bp;       /* 128 * (cap_states >> 1) bytes (handles k=1..5) */
} trellis_ws_t;

static _Thread_local trellis_ws_t g_tls_ws = {0, NULL, NULL, NULL, NULL};

static trellis_ws_t *trellis_ws_acquire(uint32_t n_states) {
    if (g_tls_ws.cap_states >= n_states) {
        return &g_tls_ws;
    }
    free(g_tls_ws.cost0);
    free(g_tls_ws.cost1);
    free(g_tls_ws.min_c);
    free(g_tls_ws.bp);
    g_tls_ws.cost0 = NULL;
    g_tls_ws.cost1 = NULL;
    g_tls_ws.min_c = NULL;
    g_tls_ws.bp    = NULL;
    g_tls_ws.cap_states = 0;

    uint32_t max_m = n_states >> 1;
    g_tls_ws.cost0 = (float *)malloc((size_t)n_states * sizeof(float));
    g_tls_ws.cost1 = (float *)malloc((size_t)n_states * sizeof(float));
    g_tls_ws.min_c = (float *)malloc((size_t)max_m * sizeof(float));
    g_tls_ws.bp    = (uint8_t *)malloc((size_t)128u * max_m);
    if (!g_tls_ws.cost0 || !g_tls_ws.cost1 || !g_tls_ws.min_c || !g_tls_ws.bp) {
        free(g_tls_ws.cost0);
        free(g_tls_ws.cost1);
        free(g_tls_ws.min_c);
        free(g_tls_ws.bp);
        g_tls_ws.cost0 = NULL;
        g_tls_ws.cost1 = NULL;
        g_tls_ws.min_c = NULL;
        g_tls_ws.bp    = NULL;
        return NULL;
    }
    g_tls_ws.cap_states = n_states;
    return &g_tls_ws;
}

/* Branchless SIMD Viterbi step for next_s = ((prev_s << k) | u) & S_MASK.
 * All K = (1 << k) children next_s = (base << k) | u share the exact same K
 * predecessors prev_s = base + hi * M (M = N >> k, hi = 0..K-1), so min-reduction
 * and backpointer storage operate on M entries instead of N (4x-16x reduction). */
static void viterbi_step(const float * restrict cost_prev,
                         float * restrict cost_curr,
                         float * restrict min_c,
                         uint8_t * restrict bp_out,
                         const float * restrict lut,
                         float wn,
                         uint32_t n_states,
                         uint32_t k) {
    if (k == 0u) {
        /* Sub-1-bit (e.g. SIOQ_RATE_075 {0,1,1,1}): 0 bits consumed, state stays prev_s,
         * codebook evaluated at state ^ (0xA5A5 & s_mask) to decorrelate from adjacent step. */
        const uint32_t xmask = 0xA5A5u & (n_states - 1u);
        for (uint32_t s = 0u; s < n_states; s++) {
            float d = wn - lut[s ^ xmask];
            cost_curr[s] = cost_prev[s] + d * d;
        }
        return;
    }
    const uint32_t K = 1u << k;
    const uint32_t M = n_states >> k;

#if SIOQ_HAVE_NEON
    /* Pass A: NEON branchless min + argmin over hi = 0..K-1 (4 bases per iter) */
    for (uint32_t base = 0; base < M; base += 4u) {
        float32x4_t vmin = vld1q_f32(cost_prev + base);
        uint32x4_t vidx = vdupq_n_u32(0u);
        for (uint32_t hi = 1u; hi < K; hi++) {
            float32x4_t vc = vld1q_f32(cost_prev + (size_t)hi * M + base);
            uint32x4_t mask = vcltq_f32(vc, vmin);
            vmin = vbslq_f32(mask, vc, vmin);
            vidx = vbslq_u32(mask, vdupq_n_u32(hi), vidx);
        }
        vst1q_f32(min_c + base, vmin);
        if (bp_out != NULL) {
            uint16x4_t v16 = vmovn_u32(vidx);
            uint8x8_t v8 = vmovn_u16(vcombine_u16(v16, v16));
            uint32_t packed4 = vget_lane_u32(vreinterpret_u32_u8(v8), 0);
            memcpy(bp_out + base, &packed4, 4u);
        }
    }

    /* Pass B: NEON fused multiply-add (wn - lut[next_s])^2 + min_c[base] */
    const float32x4_t vwn = vdupq_n_f32(wn);
    if (k == 1u) {
        const float32x2_t vwn2 = vdup_n_f32(wn);
        for (uint32_t base = 0; base < M; base++) {
            const float32x2_t vmc = vdup_n_f32(min_c[base]);
            const float * restrict l = lut + ((size_t)base << 1);
            float * restrict dst = cost_curr + ((size_t)base << 1);
            float32x2_t d = vsub_f32(vwn2, vld1_f32(l));
            vst1_f32(dst, vfma_f32(vmc, d, d));
        }
    } else if (k == 2u) {
        for (uint32_t base = 0; base < M; base++) {
            const float32x4_t vmc = vdupq_n_f32(min_c[base]);
            const float * restrict l = lut + ((size_t)base << 2);
            float * restrict dst = cost_curr + ((size_t)base << 2);
            float32x4_t d = vsubq_f32(vwn, vld1q_f32(l));
            vst1q_f32(dst, vfmaq_f32(vmc, d, d));
        }
    } else if (k == 3u) {
        for (uint32_t base = 0; base < M; base++) {
            const float32x4_t vmc = vdupq_n_f32(min_c[base]);
            const float * restrict l = lut + ((size_t)base << 3);
            float * restrict dst = cost_curr + ((size_t)base << 3);
            float32x4_t d0 = vsubq_f32(vwn, vld1q_f32(l));
            float32x4_t d1 = vsubq_f32(vwn, vld1q_f32(l + 4));
            vst1q_f32(dst,     vfmaq_f32(vmc, d0, d0));
            vst1q_f32(dst + 4, vfmaq_f32(vmc, d1, d1));
        }
    } else if (k == 4u) {
        for (uint32_t base = 0; base < M; base++) {
            const float32x4_t vmc = vdupq_n_f32(min_c[base]);
            const float * restrict l = lut + ((size_t)base << 4);
            float * restrict dst = cost_curr + ((size_t)base << 4);
            float32x4_t d0 = vsubq_f32(vwn, vld1q_f32(l));
            float32x4_t d1 = vsubq_f32(vwn, vld1q_f32(l + 4));
            float32x4_t d2 = vsubq_f32(vwn, vld1q_f32(l + 8));
            float32x4_t d3 = vsubq_f32(vwn, vld1q_f32(l + 12));
            vst1q_f32(dst,      vfmaq_f32(vmc, d0, d0));
            vst1q_f32(dst + 4,  vfmaq_f32(vmc, d1, d1));
            vst1q_f32(dst + 8,  vfmaq_f32(vmc, d2, d2));
            vst1q_f32(dst + 12, vfmaq_f32(vmc, d3, d3));
        }
    } else { /* k == 5u (32 children = 8 x float32x4_t) */
        for (uint32_t base = 0; base < M; base++) {
            const float32x4_t vmc = vdupq_n_f32(min_c[base]);
            const float * restrict l = lut + ((size_t)base << 5);
            float * restrict dst = cost_curr + ((size_t)base << 5);
            float32x4_t d0 = vsubq_f32(vwn, vld1q_f32(l));
            float32x4_t d1 = vsubq_f32(vwn, vld1q_f32(l + 4));
            float32x4_t d2 = vsubq_f32(vwn, vld1q_f32(l + 8));
            float32x4_t d3 = vsubq_f32(vwn, vld1q_f32(l + 12));
            float32x4_t d4 = vsubq_f32(vwn, vld1q_f32(l + 16));
            float32x4_t d5 = vsubq_f32(vwn, vld1q_f32(l + 20));
            float32x4_t d6 = vsubq_f32(vwn, vld1q_f32(l + 24));
            float32x4_t d7 = vsubq_f32(vwn, vld1q_f32(l + 28));
            vst1q_f32(dst,      vfmaq_f32(vmc, d0, d0));
            vst1q_f32(dst + 4,  vfmaq_f32(vmc, d1, d1));
            vst1q_f32(dst + 8,  vfmaq_f32(vmc, d2, d2));
            vst1q_f32(dst + 12, vfmaq_f32(vmc, d3, d3));
            vst1q_f32(dst + 16, vfmaq_f32(vmc, d4, d4));
            vst1q_f32(dst + 20, vfmaq_f32(vmc, d5, d5));
            vst1q_f32(dst + 24, vfmaq_f32(vmc, d6, d6));
            vst1q_f32(dst + 28, vfmaq_f32(vmc, d7, d7));
        }
    }
#else
    for (uint32_t base = 0; base < M; base++) {
        float vmin = cost_prev[base];
        uint8_t vidx = 0;
        for (uint32_t hi = 1u; hi < K; hi++) {
            float vc = cost_prev[(size_t)hi * M + base];
            uint32_t lt = (vc < vmin);
            vmin = lt ? vc : vmin;
            vidx = lt ? (uint8_t)hi : vidx;
        }
        min_c[base] = vmin;
        if (bp_out != NULL) bp_out[base] = vidx;
    }

    for (uint32_t base = 0; base < M; base++) {
        const float mc = min_c[base];
        const float * restrict l = lut + ((size_t)base << k);
        float * restrict dst = cost_curr + ((size_t)base << k);
        for (uint32_t u = 0; u < K; u++) {
            float d = wn - l[u];
            dst[u] = mc + d * d;
        }
    }
#endif
}

static uint32_t argmin_cost(const float *cost, uint32_t n_states, float *out_min) {
    uint32_t best_s = 0;
    float best_c = INFINITY;
    for (uint32_t s = 0u; s < n_states; s++) {
        if (cost[s] < best_c) {
            best_c = cost[s];
            best_s = s;
        }
    }
    if (out_min) *out_min = best_c;
    return best_s;
}

/* Forward pass over 128 steps starting at ring offset rot_off (0 or 64) */
static void run_pass_128_rot(trellis_ws_t *ws,
                             const float wn[128],
                             const uint8_t pat[4],
                             const float *lut,
                             uint32_t n_states,
                             uint32_t bp_stride,
                             uint32_t rot_off,
                             float **io_curr) {
    float *c0 = *io_curr;
    float *c1 = (c0 == ws->cost0) ? ws->cost1 : ws->cost0;
    for (uint32_t step = 0; step < 128u; step++) {
        uint32_t t = (rot_off + step) & 127u;
        viterbi_step(c0, c1, ws->min_c, ws->bp + (size_t)step * bp_stride,
                     lut, wn[t], n_states, pat[t & 3u]);
        float *tmp = c0; c0 = c1; c1 = tmp;
    }
    *io_curr = c0;
}

/* Backtrack 128 steps starting from end_state at step=127 down to step=0,
 * writing sym[(rot_off + step) & 127]. If out_mid_state != NULL, records the
 * state between step=63 and step=64 (which is t=0 when rot_off==64, or t=64 when rot_off==0). */
static uint32_t backtrack_128_rot(const uint8_t *bp, uint32_t bp_stride,
                                  const uint8_t pat[4], uint32_t s_bits,
                                  uint32_t rot_off, uint32_t end_state,
                                  uint8_t sym[128], uint32_t *out_mid_state) {
    uint32_t cur_s = end_state;
    for (int step = 127; step >= 0; step--) {
        uint32_t t = (rot_off + (uint32_t)step) & 127u;
        uint32_t k = pat[t & 3u];
        if (k == 0u) {
            sym[t] = 0u;
        } else {
            uint32_t u = cur_s & ((1u << k) - 1u);
            uint32_t base = cur_s >> k;
            uint32_t hi = (uint32_t)bp[(size_t)step * bp_stride + base];
            sym[t] = (uint8_t)u;
            cur_s = base | (hi << (s_bits - k));
        }
        if (step == 64 && out_mid_state != NULL) {
            *out_mid_state = cur_s;
        }
    }
    return cur_s;
}

sioq_status_t sioq_trellis_encode_128(const float w128[128],
                                      const sioq_trellis_cfg_t *cfg,
                                      const float *lut,
                                      float scale,
                                      uint32_t *out_words,
                                      uint16_t *out_init_state,
                                      bool *out_closed) {
    if (!w128 || !cfg || !lut || !out_words) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (!trellis_rate_valid(cfg->rate_q4)) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (cfg->state_bits != 12u && cfg->state_bits != 16u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (!isfinite(scale) || scale < 0.0f) {
        return SIOQ_ERR_INVALID_ARG;
    }

    const uint32_t s_bits    = (uint32_t)cfg->state_bits;
    const uint32_t n_states  = 1u << s_bits;
    const uint32_t bp_stride = n_states >> 1;
    const uint32_t nw        = (uint32_t)cfg->rate_q4;

    uint8_t pat[4];
    sioq_rate_pattern(cfg->rate_q4, pat);

    float wn[128];
    if (scale > 0.0f) {
        const double inv_scale = 1.0 / (double)scale;
        for (uint32_t t = 0; t < 128u; t++) {
            float wt = w128[t];
            if (!isfinite(wt)) {
                wn[t] = 0.0f;
            } else {
                double vd = (double)wt * inv_scale;
                if (!isfinite(vd)) {
                    wn[t] = 0.0f;
                } else {
                    if (vd > 1e18) vd = 1e18;
                    else if (vd < -1e18) vd = -1e18;
                    wn[t] = (float)vd;
                }
            }
        }
    } else {
        memset(wn, 0, sizeof(wn));
    }

    trellis_ws_t *ws = trellis_ws_acquire(n_states);
    if (!ws) {
        return SIOQ_ERR_OOM;
    }

    uint8_t sym[128];
    uint32_t init_state = 0;
    bool closed = false;

    if (cfg->open_chain) {
        /* 1-pass open chain: uniform 0 initial cost across all states */
        memset(ws->cost0, 0, (size_t)n_states * sizeof(float));
        float *curr = ws->cost0;
        run_pass_128_rot(ws, wn, pat, lut, n_states, bp_stride, 0u, &curr);
        uint32_t best_end = argmin_cost(curr, n_states, NULL);
        init_state = backtrack_128_rot(ws->bp, bp_stride, pat, s_bits, 0u, best_end, sym, NULL);
        closed = true;
    } else {
        /* Closed ring128 (tail-biting Viterbi):
         * Pass 0: Rotated 128-step open pass starting at t=64 (t=64..127, 0..63).
         *   - The state s_mid at step=64 (t=0) sits in the exact center of the pass
         *     with 64 steps of past context AND 64 steps of future context!
         *   - If start_s == end_s at t=64, the ring is already closed and optimal.
         * Pass 1..max_closures: Pinned circular closure passes alternating the cut
         *   point between t=0 (pinned to s_mid) and t=64 (pinned to s_64), keeping
         *   the strictly lowest-cost closed ring (guaranteed 100% closed on Pass 1!). */
        const uint32_t max_cl = (cfg->max_closures > 0u) ? cfg->max_closures : 3u;

        memset(ws->cost0, 0, (size_t)n_states * sizeof(float));
        float *curr = ws->cost0;
        run_pass_128_rot(ws, wn, pat, lut, n_states, bp_stride, 64u, &curr);
        float open_cost = 0.0f;
        uint32_t best_end = argmin_cost(curr, n_states, &open_cost);
        uint32_t s_at_0 = 0;
        uint32_t start_64 = backtrack_128_rot(ws->bp, bp_stride, pat, s_bits, 64u, best_end, sym, &s_at_0);

        if (start_64 == best_end) {
            init_state = s_at_0;
            closed = true;
        } else {
            uint8_t best_sym[128];
            float best_ring_cost = INFINITY;
            uint32_t pin_state = s_at_0;
            uint32_t rot_off = 0u;

            /* Up to min(max_cl, 2) alternating pinned passes (Pass 1 at t=0 already
             * achieves exact closure near global optimum; Pass 2 at t=64 refines if needed). */
            uint32_t n_pin = (max_cl >= 2u) ? 2u : 1u;
            for (uint32_t p = 0; p < n_pin; p++) {
                for (uint32_t s = 0; s < n_states; s++) {
                    ws->cost0[s] = INFINITY;
                }
                ws->cost0[pin_state] = 0.0f;
                curr = ws->cost0;
                run_pass_128_rot(ws, wn, pat, lut, n_states, bp_stride, rot_off, &curr);

                float ring_cost = curr[pin_state];
                uint32_t next_mid = 0;
                uint32_t start_s = backtrack_128_rot(ws->bp, bp_stride, pat, s_bits,
                                                     rot_off, pin_state, sym, &next_mid);
                if (start_s == pin_state && isfinite(ring_cost) && ring_cost < best_ring_cost) {
                    best_ring_cost = ring_cost;
                    memcpy(best_sym, sym, sizeof(best_sym));
                    init_state = (rot_off == 0u) ? pin_state : next_mid;
                    closed = true;
                }

                if (closed && isfinite(open_cost) && best_ring_cost <= open_cost + 1e-5f) {
                    break;
                }
                pin_state = next_mid;
                rot_off ^= 64u;
            }
            if (closed) {
                memcpy(sym, best_sym, sizeof(sym));
            } else {
                /* Fallback to guaranteed valid closed zero ring (state 0 -> 0) */
                memset(sym, 0, sizeof(sym));
                init_state = 0u;
                closed = true;
            }
        }
    }

    pack_symbols_128(sym, pat, nw, !cfg->open_chain, out_words);
    if (out_init_state) *out_init_state = (uint16_t)init_state;
    if (out_closed)     *out_closed = closed;
    return SIOQ_OK;
}

sioq_status_t sioq_trellis_decode_128(const uint32_t *words,
                                      uint16_t init_state,
                                      const sioq_trellis_cfg_t *cfg,
                                      const float *lut,
                                      float scale,
                                      float out_w128[128]) {
    if (!words || !cfg || !lut || !out_w128) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (!trellis_rate_valid(cfg->rate_q4)) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (cfg->state_bits != 12u && cfg->state_bits != 16u) {
        return SIOQ_ERR_INVALID_ARG;
    }

    const uint32_t s_bits = (uint32_t)cfg->state_bits;
    const uint32_t s_mask = (1u << s_bits) - 1u;
    const uint32_t nw     = (uint32_t)cfg->rate_q4;

    uint8_t pat[4];
    sioq_rate_pattern(cfg->rate_q4, pat);

    const uint32_t xmask = 0xA5A5u & s_mask;
    if (cfg->open_chain) {
        uint32_t s = (uint32_t)init_state & s_mask;
        uint32_t bp = 0;
        for (uint32_t t = 0; t < 128u; t++) {
            uint32_t k = pat[t & 3u];
            if (k == 0u) {
                out_w128[t] = lut[s ^ xmask] * scale;
            } else {
                uint32_t u = read_bits(words, bp, k);
                s = ((s << k) | u) & s_mask;
                out_w128[t] = lut[s] * scale;
                bp += k;
            }
        }
    } else {
        /* Closed ring128: stateless O(1) sliding window matching GPU sioq_lane.metal bit-for-bit! */
        const uint32_t total_bits = nw * 32u;
        uint32_t end_bit = 0;
        for (uint32_t t = 0; t < 128u; t++) {
            uint32_t k = pat[t & 3u];
            end_bit += k;
            uint32_t rev_pos = (end_bit == 0u) ? 0u : (total_bits - end_bit);
            uint32_t s = read_window_ring(words, nw, rev_pos, s_bits);
            if (k == 0u) s ^= xmask;
            out_w128[t] = lut[s] * scale;
        }
    }
    return SIOQ_OK;
}

/* Rate-aware scale selector normalized to the active codebook's actual RMS,
 * refined with a fast 3-point check on 4 sample rows of the 128x128 tile (fp16). */
static uint16_t choose_tile_scale_f16(const float tile[128 * 128],
                                      const sioq_trellis_cfg_t *cfg,
                                      const float *lut) {
    if (cfg->scale_override > 0.0f) {
        return sioq_f32_to_f16(cfg->scale_override);
    }

    double sum_sq = 0.0;
    for (uint32_t i = 0; i < 128u * 128u; i++) {
        double v = (double)tile[i];
        sum_sq += v * v;
    }
    float rms = (float)sqrt(sum_sq / (double)(128u * 128u));
    if (rms <= 0.0f) {
        return sioq_f32_to_f16(0.0f);
    }

    /* Normalize initial scale by codebook RMS (sqrt(6) ~= 2.44949 for POP25). */
    uint32_t lut_n = 1u << (uint32_t)cfg->state_bits;
    double cb_sq = 0.0;
    uint32_t cb_cnt = 0;
    for (uint32_t i = 0; i < lut_n; i += 16u) {
        double v = (double)lut[i];
        cb_sq += v * v;
        cb_cnt++;
    }
    float cb_rms = (cb_cnt > 0 && cb_sq > 0.0) ? (float)sqrt(cb_sq / (double)cb_cnt) : 1.0f;
    float base_sc = rms / cb_rms;

    static const float cand_mult[3] = { 0.78f, 0.94f, 1.06f };
    sioq_trellis_cfg_t probe_cfg = *cfg;
    probe_cfg.open_chain = true;

    uint16_t best_f16 = sioq_f32_to_f16(base_sc);
    double best_err = 1e300;
    uint32_t tmp_words[20];
    float dec[128];

    for (int ci = 0; ci < 3; ci++) {
        uint16_t sc_f16 = sioq_f32_to_f16(base_sc * cand_mult[ci]);
        float sc = sioq_f16_to_f32(sc_f16);
        if (sc <= 0.0f) continue;

        double err = 0.0;
        for (uint32_t sr = 0; sr < 4u; sr++) {
            const float *row = tile + (size_t)(sr * 32u) * 128u;
            uint16_t seed = 0;
            bool closed = false;
            if (sioq_trellis_encode_128(row, &probe_cfg, lut, sc, tmp_words, &seed, &closed) != SIOQ_OK) {
                continue;
            }
            sioq_trellis_decode_128(tmp_words, seed, &probe_cfg, lut, sc, dec);
            for (uint32_t c = 0; c < 128u; c++) {
                double d = (double)row[c] - (double)dec[c];
                err += d * d;
            }
        }
        if (err < best_err) {
            best_err = err;
            best_f16 = sc_f16;
        }
    }
    return best_f16;
}

static float *alloc_codebook_lut(const sioq_trellis_cfg_t *cfg) {
    uint32_t n_states = 1u << cfg->state_bits;
    float *lut = (float *)malloc((size_t)n_states * sizeof(float));
    if (!lut) return NULL;
    if (cfg->state_bits == 12u) {
        sioq_codebook_fill_lut12(cfg->codebook, lut);
    } else {
        sioq_codebook_fill_lut16(cfg->codebook, lut);
    }
    return lut;
}

sioq_status_t sioq_trellis_encode_matrix(const float *W,
                                         uint32_t rows, uint32_t cols,
                                         const sioq_trellis_cfg_t *cfg,
                                         uint64_t rot_seed_left,
                                         uint64_t rot_seed_right,
                                         uint8_t *out_striped,
                                         uint16_t *out_tile_scales_f16,
                                         uint16_t *out_open_seeds,
                                         sioq_trellis_stats_t *out_stats) {
    if (!W || !cfg || !out_striped || !out_tile_scales_f16) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (rows == 0u || cols == 0u || (rows & 127u) != 0u || (cols & 127u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (!trellis_rate_valid(cfg->rate_q4) || (cfg->state_bits != 12u && cfg->state_bits != 16u)) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (!sioq_codebook_is_trellis((uint32_t)cfg->codebook)) {
        return SIOQ_ERR_UNSUPPORTED;
    }
    if (cfg->open_chain && !out_open_seeds) {
        return SIOQ_ERR_INVALID_ARG;
    }

    float *lut = alloc_codebook_lut(cfg);
    float *signs_left  = (float *)malloc((size_t)rows * sizeof(float));
    float *signs_right = (float *)malloc((size_t)cols * sizeof(float));
    float *tile        = (float *)malloc((size_t)(128u * 128u) * sizeof(float));
    if (!lut || !signs_left || !signs_right || !tile) {
        free(lut);
        free(signs_left);
        free(signs_right);
        free(tile);
        return SIOQ_ERR_OOM;
    }

    sioq_gen_signs(rot_seed_left,  rows, signs_left);
    sioq_gen_signs(rot_seed_right, cols, signs_right);

    const uint32_t tr_count = rows >> 7;
    const uint32_t tc_count = cols >> 7;
    const uint32_t nw = (uint32_t)cfg->rate_q4;
    const size_t sg_bytes = trellis_group_bytes(cfg->rate_q4);

    double total_sig = 0.0;
    double total_err = 0.0;
    double sum_scales = 0.0;
    uint32_t closed_rings = 0;
    uint32_t total_rings = 0;

    uint32_t lane_words[32u * 20u];
    uint32_t striped_sg[32u * 20u];
    float dec_row[128];

    sioq_status_t st = SIOQ_OK;

    for (uint32_t tr = 0; tr < tr_count && st == SIOQ_OK; tr++) {
        const float *sL = signs_left + (size_t)tr * 128u;
        for (uint32_t tc = 0; tc < tc_count && st == SIOQ_OK; tc++) {
            const float *sR = signs_right + (size_t)tc * 128u;

            /* Extract 128x128 tile and apply orthonormal 2D FWHT-128 */
            for (uint32_t r = 0; r < 128u; r++) {
                memcpy(tile + (size_t)r * 128u,
                       W + (size_t)(tr * 128u + r) * cols + (size_t)tc * 128u,
                       128u * sizeof(float));
            }
            sioq_fwht128_2d_forward(tile, sL, sR);

            /* Quantize tile scale to fp16 BEFORE encoding so encoder == decoder scale */
            uint16_t scale_f16 = choose_tile_scale_f16(tile, cfg, lut);
            float scale = sioq_f16_to_f32(scale_f16);
            out_tile_scales_f16[(size_t)tr * tc_count + tc] = scale_f16;
            sum_scales += (double)scale;

            /* Encode 4 super-groups of 32x128 lanes */
            for (uint32_t r_sub = 0; r_sub < 4u && st == SIOQ_OK; r_sub++) {
                for (uint32_t lane = 0; lane < 32u; lane++) {
                    const uint32_t local_r = r_sub * 32u + lane;
                    const float *row = tile + (size_t)local_r * 128u;
                    uint32_t *dst_w = lane_words + (size_t)lane * nw;
                    uint16_t init_st = 0;
                    bool closed = false;

                    st = sioq_trellis_encode_128(row, cfg, lut, scale, dst_w, &init_st, &closed);
                    if (st != SIOQ_OK) break;

                    if (cfg->open_chain) {
                        const uint32_t global_r = tr * 128u + local_r;
                        out_open_seeds[(size_t)global_r * tc_count + tc] = init_st;
                    }
                    if (closed) closed_rings++;
                    total_rings++;

                    if (out_stats) {
                        sioq_trellis_decode_128(dst_w, init_st, cfg, lut, scale, dec_row);
                        for (uint32_t c = 0; c < 128u; c++) {
                            double v = (double)row[c];
                            double d = v - (double)dec_row[c];
                            total_sig += v * v;
                            total_err += d * d;
                        }
                    }
                }
                if (st != SIOQ_OK) break;

                sioq_stripe_pack_32x128(lane_words, cfg->rate_q4, striped_sg);
                size_t sg_idx = ((size_t)tr * 4u + r_sub) * tc_count + tc;
                memcpy(out_striped + sg_idx * sg_bytes, striped_sg, sg_bytes);
            }
        }
    }

    if (st == SIOQ_OK && out_stats) {
        double n_elems = (double)rows * (double)cols;
        out_stats->mse = total_err / n_elems;
        if (total_sig <= 0.0) {
            out_stats->snr_db = 0.0;
        } else if (total_err <= 0.0) {
            out_stats->snr_db = 100.0;
        } else {
            out_stats->snr_db = 10.0 * log10(total_sig / total_err);
        }
        out_stats->scale = (float)(sum_scales / (double)((size_t)tr_count * tc_count));
        out_stats->closed_rings = closed_rings;
        out_stats->total_rings = total_rings;
    }

    free(lut);
    free(signs_left);
    free(signs_right);
    free(tile);
    return st;
}

sioq_status_t sioq_trellis_decode_matrix(const uint8_t *striped,
                                         const uint16_t *tile_scales_f16,
                                         const uint16_t *open_seeds,
                                         uint32_t rows, uint32_t cols,
                                         const sioq_trellis_cfg_t *cfg,
                                         uint64_t rot_seed_left,
                                         uint64_t rot_seed_right,
                                         float *out_W) {
    if (!striped || !tile_scales_f16 || !cfg || !out_W) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (rows == 0u || cols == 0u || (rows & 127u) != 0u || (cols & 127u) != 0u) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (!trellis_rate_valid(cfg->rate_q4) || (cfg->state_bits != 12u && cfg->state_bits != 16u)) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (!sioq_codebook_is_trellis((uint32_t)cfg->codebook)) {
        return SIOQ_ERR_UNSUPPORTED;
    }
    if (cfg->open_chain && !open_seeds) {
        return SIOQ_ERR_INVALID_ARG;
    }

    float *lut = alloc_codebook_lut(cfg);
    float *signs_left  = (float *)malloc((size_t)rows * sizeof(float));
    float *signs_right = (float *)malloc((size_t)cols * sizeof(float));
    float *tile        = (float *)malloc((size_t)(128u * 128u) * sizeof(float));
    if (!lut || !signs_left || !signs_right || !tile) {
        free(lut);
        free(signs_left);
        free(signs_right);
        free(tile);
        return SIOQ_ERR_OOM;
    }

    sioq_gen_signs(rot_seed_left,  rows, signs_left);
    sioq_gen_signs(rot_seed_right, cols, signs_right);

    const uint32_t tr_count = rows >> 7;
    const uint32_t tc_count = cols >> 7;
    const uint32_t nw = (uint32_t)cfg->rate_q4;
    const size_t sg_bytes = trellis_group_bytes(cfg->rate_q4);

    uint32_t striped_sg[32u * 20u];
    uint32_t lane_words[32u * 20u];

    sioq_status_t st = SIOQ_OK;

    for (uint32_t tr = 0; tr < tr_count && st == SIOQ_OK; tr++) {
        const float *sL = signs_left + (size_t)tr * 128u;
        for (uint32_t tc = 0; tc < tc_count && st == SIOQ_OK; tc++) {
            const float *sR = signs_right + (size_t)tc * 128u;
            const float scale = sioq_f16_to_f32(tile_scales_f16[(size_t)tr * tc_count + tc]);

            for (uint32_t r_sub = 0; r_sub < 4u && st == SIOQ_OK; r_sub++) {
                size_t sg_idx = ((size_t)tr * 4u + r_sub) * tc_count + tc;
                memcpy(striped_sg, striped + sg_idx * sg_bytes, sg_bytes);
                sioq_stripe_unpack_32x128(striped_sg, cfg->rate_q4, lane_words);

                for (uint32_t lane = 0; lane < 32u; lane++) {
                    const uint32_t local_r = r_sub * 32u + lane;
                    const uint32_t global_r = tr * 128u + local_r;
                    uint16_t seed = cfg->open_chain
                        ? open_seeds[(size_t)global_r * tc_count + tc]
                        : 0u;
                    st = sioq_trellis_decode_128(lane_words + (size_t)lane * nw,
                                                 seed, cfg, lut, scale,
                                                 tile + (size_t)local_r * 128u);
                    if (st != SIOQ_OK) break;
                }
            }
            if (st != SIOQ_OK) break;

            /* Inverse 2D FWHT-128 back to unrotated weight domain */
            sioq_fwht128_2d_inverse(tile, sL, sR);
            for (uint32_t r = 0; r < 128u; r++) {
                memcpy(out_W + (size_t)(tr * 128u + r) * cols + (size_t)tc * 128u,
                       tile + (size_t)r * 128u,
                       128u * sizeof(float));
            }
        }
    }

    free(lut);
    free(signs_left);
    free(signs_right);
    free(tile);
    return st;
}

/* =========================================================================
 * v0.9.3: Diagonal-Hessian Weighted Tail-Biting Viterbi (CurveTQ + CoS-VQ)
 * ========================================================================= */

static void viterbi_step_weighted(const float * restrict cost_prev,
                                  float * restrict cost_curr,
                                  float * restrict min_c,
                                  uint8_t * restrict bp_out,
                                  const float * restrict lut,
                                  float wn,
                                  float hw,
                                  uint32_t n_states,
                                  uint32_t k) {
    if (k == 0u) {
        const uint32_t xmask = 0xA5A5u & (n_states - 1u);
        for (uint32_t s = 0u; s < n_states; s++) {
            float d = wn - lut[s ^ xmask];
            cost_curr[s] = cost_prev[s] + hw * d * d;
        }
        return;
    }
    const uint32_t K = 1u << k;
    const uint32_t M = n_states >> k;
    for (uint32_t base = 0u; base < M; base++) {
        float vmin = cost_prev[base];
        uint8_t vidx = 0u;
        for (uint32_t hi = 1u; hi < K; hi++) {
            float vc = cost_prev[(size_t)hi * M + base];
            if (vc < vmin) {
                vmin = vc;
                vidx = (uint8_t)hi;
            }
        }
        min_c[base] = vmin;
        if (bp_out != NULL) bp_out[base] = vidx;
    }
    for (uint32_t base = 0u; base < M; base++) {
        const float mc = min_c[base];
        const float * restrict l = lut + ((size_t)base << k);
        float * restrict dst = cost_curr + ((size_t)base << k);
        for (uint32_t u = 0u; u < K; u++) {
            float d = wn - l[u];
            dst[u] = mc + hw * d * d;
        }
    }
}

sioq_status_t sioq_trellis_encode_128_weighted(const float w128[128],
                                               const float h128[128],
                                               const sioq_trellis_cfg_t *cfg,
                                               const float *lut,
                                               float scale,
                                               uint32_t *out_words,
                                               uint16_t *out_init_state,
                                               bool *out_closed) {
    if (!h128) {
        return sioq_trellis_encode_128(w128, cfg, lut, scale, out_words, out_init_state, out_closed);
    }
    if (!w128 || !cfg || !lut || !out_words) return SIOQ_ERR_INVALID_ARG;
    if (!trellis_rate_valid(cfg->rate_q4)) return SIOQ_ERR_INVALID_ARG;
    if (cfg->state_bits != 12u && cfg->state_bits != 16u) return SIOQ_ERR_INVALID_ARG;
    if (!isfinite(scale) || scale < 0.0f) return SIOQ_ERR_INVALID_ARG;

    const uint32_t s_bits    = (uint32_t)cfg->state_bits;
    const uint32_t n_states  = 1u << s_bits;
    const uint32_t bp_stride = n_states >> 1u;
    const uint32_t nw        = (uint32_t)cfg->rate_q4;

    uint8_t pat[4];
    sioq_rate_pattern(cfg->rate_q4, pat);

    float wn[128], hw[128];
    const double inv_scale = (scale > 0.0f) ? (1.0 / (double)scale) : 0.0;
    for (uint32_t t = 0u; t < 128u; t++) {
        wn[t] = (scale > 0.0f && isfinite(w128[t])) ? (float)((double)w128[t] * inv_scale) : 0.0f;
        hw[t] = (isfinite(h128[t]) && h128[t] > 0.0f) ? h128[t] : 1e-6f;
    }

    trellis_ws_t *ws = trellis_ws_acquire(n_states);
    if (!ws) return SIOQ_ERR_OOM;

    /* Pass 0: Rotated 128-step open pass starting at t=64 (t=64..127, 0..63), matching
     * sioq_trellis_encode_128 so t=0..7 sits in the middle with full 64-step past & future context. */
    memset(ws->cost0, 0, (size_t)n_states * sizeof(float));
    float *c0 = ws->cost0;
    float *c1 = ws->cost1;
    for (uint32_t step = 0u; step < 128u; step++) {
        uint32_t t = (64u + step) & 127u;
        viterbi_step_weighted(c0, c1, ws->min_c, ws->bp + (size_t)step * bp_stride,
                              lut, wn[t], hw[t], n_states, pat[t & 3u]);
        float *tmp = c0; c0 = c1; c1 = tmp;
    }
    float open_cost = 0.0f;
    uint32_t best_end = argmin_cost(c0, n_states, &open_cost);
    uint8_t sym[128];
    uint32_t s_at_0 = 0u;
    uint32_t start_64 = backtrack_128_rot(ws->bp, bp_stride, pat, s_bits, 64u, best_end, sym, &s_at_0);
    bool closed = (start_64 == best_end);
    uint32_t init_state = s_at_0;

    if (!closed && !cfg->open_chain) {
        /* Alternating pinned passes at rot_off=64 (never cuts t=0) and rot_off=0 (never cuts t=64);
         * pick the strictly lowest Hessian-weighted closed ring. */
        uint8_t best_sym[128];
        float best_ring_cost = INFINITY;
        uint32_t pin_candidates[2] = { best_end, s_at_0 };
        uint32_t rot_candidates[2] = { 64u, 0u };
        for (uint32_t p = 0u; p < 2u; p++) {
            uint32_t pin_state = pin_candidates[p];
            uint32_t rot_off = rot_candidates[p];
            for (uint32_t s = 0u; s < n_states; s++) ws->cost0[s] = INFINITY;
            ws->cost0[pin_state] = 0.0f;
            c0 = ws->cost0;
            c1 = ws->cost1;
            for (uint32_t step = 0u; step < 128u; step++) {
                uint32_t t = (rot_off + step) & 127u;
                viterbi_step_weighted(c0, c1, ws->min_c, ws->bp + (size_t)step * bp_stride,
                                      lut, wn[t], hw[t], n_states, pat[t & 3u]);
                float *tmp = c0; c0 = c1; c1 = tmp;
            }
            float ring_cost = c0[pin_state];
            uint32_t next_mid = 0u;
            uint32_t start_s = backtrack_128_rot(ws->bp, bp_stride, pat, s_bits,
                                                 rot_off, pin_state, sym, &next_mid);
            if (start_s == pin_state && isfinite(ring_cost) && ring_cost < best_ring_cost) {
                best_ring_cost = ring_cost;
                memcpy(best_sym, sym, sizeof(best_sym));
                init_state = (rot_off == 0u) ? pin_state : next_mid;
                closed = true;
            }
        }
        if (closed) {
            memcpy(sym, best_sym, sizeof(sym));
        } else {
            memset(sym, 0, sizeof(sym));
            init_state = 0u;
            closed = true;
        }
    }

    pack_symbols_128(sym, pat, nw, !cfg->open_chain, out_words);
    if (out_init_state) *out_init_state = (uint16_t)init_state;
    if (out_closed)     *out_closed = closed;
    return SIOQ_OK;
}

sioq_status_t sioq_trellis_encode_matrix_curvetq(const float *W,
                                                 const float *h_diag,
                                                 uint32_t rows, uint32_t cols,
                                                 const sioq_trellis_cfg_t *cfg,
                                                 uint8_t *out_striped,
                                                 uint16_t *out_tile_scales_f16,
                                                 sioq_trellis_stats_t *out_stats) {
    if (!W || !cfg || !out_striped || !out_tile_scales_f16) return SIOQ_ERR_INVALID_ARG;
    if (rows == 0u || cols == 0u || (rows & 127u) != 0u || (cols & 127u) != 0u) return SIOQ_ERR_INVALID_ARG;
    if (!trellis_rate_valid(cfg->rate_q4) || (cfg->state_bits != 12u && cfg->state_bits != 16u)) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (!sioq_codebook_is_trellis((uint32_t)cfg->codebook)) return SIOQ_ERR_UNSUPPORTED;
    if (cfg->open_chain) return SIOQ_ERR_INVALID_ARG;

    float *lut = alloc_codebook_lut(cfg);
    if (!lut) return SIOQ_ERR_OOM;

    /* Compute codebook RMS */
    const uint32_t lut_n = 1u << (uint32_t)cfg->state_bits;
    double cb_sq = 0.0;
    uint32_t cb_cnt = 0u;
    for (uint32_t i = 0u; i < lut_n; i += 16u) {
        cb_sq += (double)lut[i] * (double)lut[i];
        cb_cnt++;
    }
    const float cb_rms = (cb_cnt > 0u && cb_sq > 0.0) ? (float)sqrt(cb_sq / (double)cb_cnt) : 1.0f;

    const uint32_t tr_count = rows >> 7u;
    const uint32_t tc_count = cols >> 7u;
    const uint32_t nw = (uint32_t)cfg->rate_q4;
    const size_t sg_bytes = trellis_group_bytes(cfg->rate_q4);

    uint32_t *best_tile_words = (uint32_t *)malloc((size_t)128u * nw * sizeof(uint32_t));
    uint32_t *cand_tile_words = (uint32_t *)malloc((size_t)128u * nw * sizeof(uint32_t));
    float *cand_unit = (float *)malloc((size_t)(128u * 128u) * sizeof(float));
    if (!best_tile_words || !cand_tile_words || !cand_unit) {
        free(lut); free(best_tile_words); free(cand_tile_words); free(cand_unit);
        return SIOQ_ERR_OOM;
    }

    static const float k_cosvq_probes[3] = { 0.85f, 1.00f, 1.18f };
    uint32_t striped_sg[32u * 20u];
    double total_sig = 0.0, total_err = 0.0, sum_scales = 0.0;
    uint32_t closed_rings = 0u, total_rings = 0u;
    sioq_status_t st = SIOQ_OK;

    for (uint32_t tr = 0u; tr < tr_count && st == SIOQ_OK; tr++) {
        for (uint32_t tc = 0u; tc < tc_count && st == SIOQ_OK; tc++) {
            const float *h128 = h_diag ? (h_diag + (size_t)tc * 128u) : NULL;

            /* Weighted tile RMS -> base scale */
            double ss = 0.0, wsum = 0.0;
            for (uint32_t r = 0u; r < 128u; r++) {
                const float *wrow = W + (size_t)(tr * 128u + r) * cols + (size_t)tc * 128u;
                for (uint32_t c = 0u; c < 128u; c++) {
                    double hw = h128 ? (double)h128[c] : 1.0;
                    ss += hw * (double)wrow[c] * (double)wrow[c];
                    wsum += hw;
                }
            }
            const float base_sc = (cfg->scale_override > 0.0f)
                ? cfg->scale_override
                : ((wsum > 0.0 && ss > 0.0) ? ((float)sqrt(ss / wsum) / cb_rms) : 0.0f);

            double best_tile_err = 1e300;
            uint16_t best_scale_f16 = sioq_f32_to_f16(base_sc);
            uint32_t best_closed = 0u;
            const int n_probes = (cfg->scale_override > 0.0f || base_sc <= 0.0f) ? 1 : 3;

            for (int p = 0; p < n_probes && st == SIOQ_OK; p++) {
                const float sp = (n_probes == 1) ? base_sc : (base_sc * k_cosvq_probes[p]);
                double cnum = 0.0, cden = 0.0;
                uint32_t p_closed = 0u;
                for (uint32_t r = 0u; r < 128u; r++) {
                    const float *wrow = W + (size_t)(tr * 128u + r) * cols + (size_t)tc * 128u;
                    uint32_t *dst_w = cand_tile_words + (size_t)r * nw;
                    uint16_t init_st = 0u;
                    bool closed = false;
                    st = sioq_trellis_encode_128_weighted(wrow, h128, cfg, lut, sp, dst_w, &init_st, &closed);
                    if (st != SIOQ_OK) break;
                    if (closed) p_closed++;
                    float *urow = cand_unit + (size_t)r * 128u;
                    (void)sioq_trellis_decode_128(dst_w, init_st, cfg, lut, 1.0f, urow);
                    for (uint32_t c = 0u; c < 128u; c++) {
                        double hw = h128 ? (double)h128[c] : 1.0;
                        cnum += hw * (double)wrow[c] * (double)urow[c];
                        cden += hw * (double)urow[c] * (double)urow[c];
                    }
                }
                if (st != SIOQ_OK) break;

                /* Closed-form Hessian-weighted LS scale refit (CoS-VQ) */
                const float s_opt_raw = (cden > 1e-20 && cnum > 0.0) ? (float)(cnum / cden) : sp;
                const uint16_t s_f16 = sioq_f32_to_f16(s_opt_raw);
                const float s_q = sioq_f16_to_f32(s_f16);
                double terr = 0.0;
                for (uint32_t r = 0u; r < 128u; r++) {
                    const float *wrow = W + (size_t)(tr * 128u + r) * cols + (size_t)tc * 128u;
                    const float *urow = cand_unit + (size_t)r * 128u;
                    for (uint32_t c = 0u; c < 128u; c++) {
                        double hw = h128 ? (double)h128[c] : 1.0;
                        double d = (double)wrow[c] - (double)urow[c] * (double)s_q;
                        terr += hw * d * d;
                    }
                }
                if (terr < best_tile_err) {
                    best_tile_err = terr;
                    best_scale_f16 = s_f16;
                    best_closed = p_closed;
                    memcpy(best_tile_words, cand_tile_words, (size_t)128u * nw * sizeof(uint32_t));
                }
            }
            if (st != SIOQ_OK) break;

            out_tile_scales_f16[(size_t)tr * tc_count + tc] = best_scale_f16;
            const float best_sc = sioq_f16_to_f32(best_scale_f16);
            sum_scales += (double)best_sc;
            closed_rings += best_closed;
            total_rings += 128u;

            for (uint32_t r_sub = 0u; r_sub < 4u; r_sub++) {
                sioq_stripe_pack_32x128(best_tile_words + (size_t)(r_sub * 32u) * nw,
                                         cfg->rate_q4, striped_sg);
                size_t sg_idx = ((size_t)tr * 4u + r_sub) * tc_count + tc;
                memcpy(out_striped + sg_idx * sg_bytes, striped_sg, sg_bytes);
            }
            if (out_stats) {
                float dec_row[128];
                for (uint32_t r = 0u; r < 128u; r++) {
                    const float *wrow = W + (size_t)(tr * 128u + r) * cols + (size_t)tc * 128u;
                    (void)sioq_trellis_decode_128(best_tile_words + (size_t)r * nw, 0u, cfg, lut, best_sc, dec_row);
                    for (uint32_t c = 0u; c < 128u; c++) {
                        double v = (double)wrow[c];
                        double d = v - (double)dec_row[c];
                        total_sig += v * v;
                        total_err += d * d;
                    }
                }
            }
        }
    }

    if (st == SIOQ_OK && out_stats) {
        double n_elems = (double)rows * (double)cols;
        out_stats->mse = total_err / n_elems;
        out_stats->snr_db = (total_sig <= 0.0) ? 0.0 : ((total_err <= 0.0) ? 100.0 : (10.0 * log10(total_sig / total_err)));
        out_stats->scale = (float)(sum_scales / (double)((size_t)tr_count * tc_count));
        out_stats->closed_rings = closed_rings;
        out_stats->total_rings = total_rings;
    }

    free(lut); free(best_tile_words); free(cand_tile_words); free(cand_unit);
    return st;
}

sioq_status_t sioq_trellis_decode_matrix_norot(const uint8_t *striped,
                                               const uint16_t *tile_scales_f16,
                                               uint32_t rows, uint32_t cols,
                                               const sioq_trellis_cfg_t *cfg,
                                               float *out_W) {
    if (!striped || !tile_scales_f16 || !cfg || !out_W) return SIOQ_ERR_INVALID_ARG;
    if (rows == 0u || cols == 0u || (rows & 127u) != 0u || (cols & 127u) != 0u) return SIOQ_ERR_INVALID_ARG;
    if (!trellis_rate_valid(cfg->rate_q4) || (cfg->state_bits != 12u && cfg->state_bits != 16u)) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (!sioq_codebook_is_trellis((uint32_t)cfg->codebook)) return SIOQ_ERR_UNSUPPORTED;

    float *lut = alloc_codebook_lut(cfg);
    if (!lut) return SIOQ_ERR_OOM;

    const uint32_t tr_count = rows >> 7u;
    const uint32_t tc_count = cols >> 7u;
    const uint32_t nw = (uint32_t)cfg->rate_q4;
    const size_t sg_bytes = trellis_group_bytes(cfg->rate_q4);
    uint32_t striped_sg[32u * 20u];
    uint32_t lane_words[32u * 20u];
    sioq_status_t st = SIOQ_OK;

    for (uint32_t tr = 0u; tr < tr_count && st == SIOQ_OK; tr++) {
        for (uint32_t tc = 0u; tc < tc_count && st == SIOQ_OK; tc++) {
            const float scale = sioq_f16_to_f32(tile_scales_f16[(size_t)tr * tc_count + tc]);
            for (uint32_t r_sub = 0u; r_sub < 4u && st == SIOQ_OK; r_sub++) {
                size_t sg_idx = ((size_t)tr * 4u + r_sub) * tc_count + tc;
                memcpy(striped_sg, striped + sg_idx * sg_bytes, sg_bytes);
                sioq_stripe_unpack_32x128(striped_sg, cfg->rate_q4, lane_words);
                for (uint32_t lane = 0u; lane < 32u; lane++) {
                    const uint32_t global_r = tr * 128u + r_sub * 32u + lane;
                    st = sioq_trellis_decode_128(lane_words + (size_t)lane * nw,
                                                 0u, cfg, lut, scale,
                                                 out_W + (size_t)global_r * cols + (size_t)tc * 128u);
                    if (st != SIOQ_OK) break;
                }
            }
        }
    }

    free(lut);
    return st;
}
