#ifndef SIOQ_HARDENING_H
#define SIOQ_HARDENING_H

#include "sioq_math.h"
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* =========================================================================
 * Internal Numeric Hardening Helpers (SIOQ v0.9.6+)
 * - Fail-closed IEEE-754 FP16 scale validation (rejects NaN, +/-Inf, <0, -0.0)
 * - Rounding-mode-independent tie-to-even (RNE) clamp-before-cast integer quantizer
 * - Overflow/subnormal-safe FP16 scale encoder (zero silent flush on small rows,
 *   fail-closed on FP16 overflow > 65504.0f)
 * - Overflow-safe 64-bit multiplication check
 * ========================================================================= */

static inline bool sioq_f16_is_finite(uint16_t h) {
    return (h & 0x7C00u) != 0x7C00u;
}

static inline bool sioq_f16_is_finite_nonneg(uint16_t h) {
    return ((h & 0x7C00u) != 0x7C00u) && ((h & 0x8000u) == 0u);
}

static inline sioq_status_t sioq_validate_finite_f32(const float *buf, size_t n) {
    for (size_t i = 0u; i < n; ++i) {
        if (!isfinite(buf[i])) return SIOQ_ERR_INVALID_ARG;
    }
    return SIOQ_OK;
}

static inline sioq_status_t sioq_validate_scales_f16_nonneg(const uint16_t *scales, size_t n) {
    for (size_t i = 0u; i < n; ++i) {
        if (!sioq_f16_is_finite_nonneg(scales[i])) return SIOQ_ERR_INVALID_ARG;
    }
    return SIOQ_OK;
}

/* Explicit round-to-nearest-even (tie-to-even), clamped to [lo, hi] BEFORE integer cast.
 * Independent of host FE_* rounding mode; zero UB on overflow/NaN. */
static inline int32_t sioq_rne_clamp_i32(float x, int32_t lo, int32_t hi) {
    if (!isfinite(x)) {
        if (isnan(x)) return (lo <= 0 && hi >= 0) ? 0 : lo;
        return (x < 0.0f) ? lo : hi;
    }
    const float flo = (float)lo;
    const float fhi = (float)hi;
    if (x <= flo) return lo;
    if (x >= fhi) return hi;
    const float f = floorf(x);
    const float frac = x - f;
    int32_t q;
    if (frac < 0.5f) {
        q = (int32_t)f;
    } else if (frac > 0.5f) {
        q = (int32_t)f + 1;
    } else {
        const int32_t fl = (int32_t)f;
        q = ((fl % 2) != 0) ? (fl + 1) : fl;
    }
    if (q < lo) q = lo;
    if (q > hi) q = hi;
    return q;
}

/* Encode non-negative finite scale to IEEE-754 FP16:
 * - Rejects NaN, +/-Inf, negative values (SIOQ_ERR_INVALID_ARG).
 * - Exact 0.0f -> 0x0000u.
 * - Overflow > 65504.0f (or f16 conversion to Inf) -> SIOQ_ERR_OVERFLOW.
 * - Subnormal nonzero underflow (raw_scale > 0.0f -> 0x0000u) -> clamps to
 *   minimum positive FP16 subnormal 0x0001u (2^-24 ~= 5.96e-8) so small nonzero
 *   rows never silently vanish to zero. */
static inline sioq_status_t sioq_encode_scale_f16(float raw_scale, uint16_t *out_f16) {
    if (!out_f16 || !isfinite(raw_scale) || raw_scale < 0.0f) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (raw_scale == 0.0f) {
        *out_f16 = 0x0000u;
        return SIOQ_OK;
    }
    if (raw_scale > 65504.0f) {
        return SIOQ_ERR_OVERFLOW;
    }
    uint16_t h = sioq_f32_to_f16(raw_scale);
    if (!sioq_f16_is_finite_nonneg(h)) {
        return SIOQ_ERR_OVERFLOW;
    }
    if (h == 0x0000u) {
        h = 0x0001u;
    }
    *out_f16 = h;
    return SIOQ_OK;
}

/* Encode arbitrary finite signed value (e.g. affine bias) to FP16, failing closed on overflow/non-finite. */
static inline sioq_status_t sioq_encode_signed_f16(float val, uint16_t *out_f16) {
    if (!out_f16 || !isfinite(val)) {
        return SIOQ_ERR_INVALID_ARG;
    }
    if (fabsf(val) > 65504.0f) {
        return SIOQ_ERR_OVERFLOW;
    }
    uint16_t h = sioq_f32_to_f16(val);
    if (!sioq_f16_is_finite(h)) {
        return SIOQ_ERR_OVERFLOW;
    }
    *out_f16 = h;
    return SIOQ_OK;
}

static inline bool sioq_mul_u64_checked(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0ULL && b > UINT64_MAX / a) return false;
    *out = a * b;
    return true;
}

#endif /* SIOQ_HARDENING_H */
