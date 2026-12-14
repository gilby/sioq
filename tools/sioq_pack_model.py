#!/usr/bin/env python3
"""
SiOQ v0.9.0 Streaming Multi-ABI & Canonical Safetensors -> .sioq Model Packer.

Zero-copy mmap weight format and mixed-precision packaging/kernel packer supporting:
  - layout_abi = 16 (canonical) : Portable unswizzled canonical distribution ABI (4,096 B)
  - layout_abi = 1  (nax)       : Apple Silicon M5+ Metal 4.1 NAX (16,384 B)
  - layout_abi = 2  (msimd)     : Apple Silicon M1-M4 Metal 3.2 SIMD (16,384 B)
  - layout_abi = 3  (sm12x)     : NVIDIA Blackwell Edge/WS sm_121a/sm_120 (4,096 B)
  - layout_abi = 4  (gfx115x)   : AMD RDNA 3.5 Strix Halo gfx1151 (4,096 B)
  - layout_abi = 5..12          : NVIDIA sm8x/sm70/sm100/sm90, AMD CDNA3/4/RDNA4, Intel Xe2 (4,096 B)

Canonical v0.9 recipes (`--recipe hi-i8 | mxfp`):
  - `hi-i8` : Direct-INT8 Hadamard Family H (`HI8` / `HI6` / MSE-clipped `HI4_ROW_U4` &
              `HI4_G128_U4` with packed `scales`, `aux_bytes=0`, selective `ROT_HWIDE` on
              `o_proj`/`shared_down`/`lm_head`, shared per-layer MoE seeds) + `POP25` Family T.
  - `mxfp`  : Native OCP microscaling Family H (`FP6_E2M3` dense + `MXFP4` or `NVFP4` experts).

Pure Python 3 standard library + `libsioq` C codecs & library-computed `weights_sha256`.
"""

from __future__ import annotations

import argparse
import array
import ctypes
import hashlib
import json
import math
import os
import re
import struct
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple, Union

# =============================================================================
# Constants matching include/sioq_format.h (v0.9.0)
# =============================================================================

SIOQ_ABI_DEFAULT = 0
SIOQ_ABI_APPLE_NAX = 1
SIOQ_ABI_APPLE_MSIMD = 2
SIOQ_ABI_NV_SM12X = 3
SIOQ_ABI_AMD_GFX115X = 4
SIOQ_ABI_NV_SM8X = 5
SIOQ_ABI_NV_SM70 = 6
SIOQ_ABI_NV_SM100 = 7
SIOQ_ABI_NV_SM90 = 8
SIOQ_ABI_AMD_CDNA3 = 9
SIOQ_ABI_AMD_CDNA4 = 10
SIOQ_ABI_AMD_RDNA4 = 11
SIOQ_ABI_INTEL_XE2 = 12
SIOQ_ABI_CANONICAL = 16

ABI_NAME_TO_ENUM: Dict[str, int] = {
    "canonical": SIOQ_ABI_CANONICAL,
    "nax": SIOQ_ABI_APPLE_NAX,
    "msimd": SIOQ_ABI_APPLE_MSIMD,
    "sm12x": SIOQ_ABI_NV_SM12X,
    "gfx115x": SIOQ_ABI_AMD_GFX115X,
    "sm8x": SIOQ_ABI_NV_SM8X,
    "sm70": SIOQ_ABI_NV_SM70,
    "sm100": SIOQ_ABI_NV_SM100,
    "sm90": SIOQ_ABI_NV_SM90,
    "cdna3": SIOQ_ABI_AMD_CDNA3,
    "cdna4": SIOQ_ABI_AMD_CDNA4,
    "rdna4": SIOQ_ABI_AMD_RDNA4,
    "xe2": SIOQ_ABI_INTEL_XE2,
}

ABI_DEFAULT_ALIGN: Dict[int, int] = {
    SIOQ_ABI_DEFAULT: 16384,
    SIOQ_ABI_APPLE_NAX: 16384,
    SIOQ_ABI_APPLE_MSIMD: 16384,
    SIOQ_ABI_NV_SM12X: 4096,
    SIOQ_ABI_AMD_GFX115X: 4096,
    SIOQ_ABI_NV_SM8X: 4096,
    SIOQ_ABI_NV_SM70: 4096,
    SIOQ_ABI_NV_SM100: 4096,
    SIOQ_ABI_NV_SM90: 4096,
    SIOQ_ABI_AMD_CDNA3: 4096,
    SIOQ_ABI_AMD_CDNA4: 4096,
    SIOQ_ABI_AMD_RDNA4: 4096,
    SIOQ_ABI_INTEL_XE2: 4096,
    SIOQ_ABI_CANONICAL: 4096,
}

SIOQ_PROFILE_L0_LOSSLESS = 0
SIOQ_PROFILE_P3_INT8_EXACT = 3
SIOQ_HDR_FLAG_WEIGHTS_SHA256 = 1 << 20
SIOQ_HDR_FLAG_CANONICAL = 1 << 24

SIOQ_TFLAG_CLASS_B_A16_DECODE = 1 << 0
SIOQ_TFLAG_MSE_CLIPPED = 1 << 1
SIOQ_TFLAG_SHARED_MOE_SEED = 1 << 2
SIOQ_TFLAG_CURVETQ_NOROT = 1 << 3
SIOQ_TFLAG_SINQ_NORM = 1 << 4

SIOQ_TIER_NATIVE_BF16 = 0
SIOQ_TIER_FP8_E4M3 = 3
SIOQ_TIER_MXFP4 = 4
SIOQ_TIER_NVFP4 = 5
SIOQ_TIER_TRELLIS_I8 = 6
SIOQ_TIER_PRQ_I8 = 7
SIOQ_TIER_PRQ_FP4 = 8
SIOQ_TIER_L0_BF16_TOP3 = 10
SIOQ_TIER_HI8 = 17
SIOQ_TIER_HSQ4 = 18
SIOQ_TIER_FP6_E2M3 = 20
SIOQ_TIER_AFFINE_Q4_G64 = 21
SIOQ_TIER_AFFINE_Q6_G64 = 22
SIOQ_TIER_HI6 = 23
SIOQ_TIER_HI4 = 24

SIOQ_ACT_FP16 = 0
SIOQ_ACT_BF16 = 1
SIOQ_ACT_I8_ROT = 2

SIOQ_ROT_NONE = 0
SIOQ_ROT_H128 = 1
SIOQ_ROT_HWIDE = 2

SIOQ_SCALE_NONE = 0
SIOQ_SCALE_TILE128_FP16 = 1
SIOQ_SCALE_UE8M0_RAW = 2
SIOQ_SCALE_L0_TOP3_EXP = 4
SIOQ_SCALE_HSQ4_ROW_U4_G16 = 8
SIOQ_SCALE_G16_E4M3_TENSOR = 9
SIOQ_SCALE_G64_AFFINE_SB16 = 10
SIOQ_SCALE_HI_ROW_F16 = 11
SIOQ_SCALE_HI_G128_F16 = 12
SIOQ_SCALE_HI4_G128_U4 = 13
SIOQ_SCALE_HSQ4_ROW_U2_G8 = 14
SIOQ_SCALE_HI4_ROW_U4 = 15

SIOQ_CB_CPT_I8 = 1
SIOQ_CB_CPT_FP8 = 2
SIOQ_CB_POP25 = 8

POP25_RATE_Q4: Dict[str, int] = {
    "POP25_150": 6,
    "POP25_175": 7,
    "POP25_200": 8,
    "POP25_225": 9,
    "POP25_250": 10,
    "POP25_275": 11,
    "POP25_300": 12,
}

TRELLIS_V093_SPEC: Dict[str, Tuple[int, int, bool]] = {
    # tier_name: (rate_q4, codebook, norot_curvetq)
    "CPT_I8_150":  (6,  SIOQ_CB_CPT_I8,  False),
    "CPT_I8_200":  (8,  SIOQ_CB_CPT_I8,  False),
    "CPT_I8_250":  (10, SIOQ_CB_CPT_I8,  False),
    "CPT_I8_300":  (12, SIOQ_CB_CPT_I8,  False),
    "CPT_FP8_200": (8,  SIOQ_CB_CPT_FP8, False),
    "CPT_FP8_250": (10, SIOQ_CB_CPT_FP8, False),
    "CPT_FP8_300": (12, SIOQ_CB_CPT_FP8, False),
    "CURVETQ_200": (8,  SIOQ_CB_CPT_I8,  True),
    "CURVETQ_250": (10, SIOQ_CB_CPT_I8,  True),
    "CURVETQ_300": (12, SIOQ_CB_CPT_I8,  True),
}

SUPPORTED_TIERS = (
    "HI8", "HI6", "HI4_ROW_U4", "HI4_G128_U4",
    "HSQ4_UNIF_G8", "HSQ4_GAUSS_G16",
    "PRQ_I8", "PRQ_FP4",
    "POP25_150", "POP25_175", "POP25_200", "POP25_225", "POP25_250", "POP25_275", "POP25_300",
    "CPT_I8_150", "CPT_I8_200", "CPT_I8_250", "CPT_I8_300",
    "CPT_FP8_200", "CPT_FP8_250", "CPT_FP8_300",
    "CURVETQ_200", "CURVETQ_250", "CURVETQ_300",
    "MXFP4", "NVFP4", "E2M3", "Q6_g64", "Q4_g64", "MXFP8", "BF16", "L0_BF16_TOP3",
)

OPTIMIZE_MODES = ("both", "speed", "quality")


def select_packing_tiers(
    optimize: str,
    abi: str = "canonical",
    target_bpw: Optional[float] = None,
) -> Tuple[str, str]:
    """Select (dense_tier, expert_tier) for SiOQ v0.9.3 optimization goal:
      - optimize == 'speed'   : maximum tok/s & minimal compute overhead
      - optimize == 'quality' : maximum KL/SQNR fidelity per bit budget
      - optimize == 'both'    : Pareto-optimal Speed + Quality (default v0.9.3)
    """
    opt = optimize.lower()
    if opt == "balanced":
        opt = "both"
    if opt not in OPTIMIZE_MODES:
        raise ValueError(f"Unsupported optimize mode '{optimize}'; choose from {OPTIMIZE_MODES}")

    is_nv_fp4 = abi in ("sm12x", "sm100", "cdna4")

    if target_bpw is not None:
        b = float(target_bpw)
        if b >= 10.0:
            t = "BF16" if opt == "speed" else "L0_BF16_TOP3"
            return (t, t)
        if b >= 7.5:
            t = "MXFP8" if is_nv_fp4 else "HI8"
            return (t, t)
        if b >= 5.5:
            if is_nv_fp4:
                return ("E2M3", "E2M3")
            t = "Q6_g64" if opt == "quality" else "HI6"
            return ("HI8" if opt == "quality" else t, t)
        if b >= 3.75:
            if is_nv_fp4:
                return ("E2M3", "NVFP4")
            e_t = "HSQ4_GAUSS_G16" if opt == "quality" else "HSQ4_UNIF_G8"
            d_t = "HI8" if opt == "quality" else ("HI6" if opt == "both" else "HSQ4_UNIF_G8")
            return (d_t, e_t)
        if b >= 2.75:
            d_t = "E2M3" if is_nv_fp4 else "HI6"
            if opt == "speed":
                return (d_t, "POP25_300")
            if opt == "quality":
                return ("HI8" if not is_nv_fp4 else "E2M3", "CURVETQ_300" if not is_nv_fp4 else "CPT_FP8_300")
            return (d_t, "CURVETQ_300" if not is_nv_fp4 else "CPT_FP8_300")
        if b >= 2.25:
            d_t = "E2M3" if is_nv_fp4 else "HI6"
            if opt == "speed":
                return (d_t, "POP25_250")
            return (d_t, "CURVETQ_250" if not is_nv_fp4 else "CPT_FP8_250")
        # 1.5 - 2.0 bpw
        d_t = "E2M3" if is_nv_fp4 else "HI6"
        if opt == "speed":
            return (d_t, "PRQ_FP4" if is_nv_fp4 else "PRQ_I8")
        if b <= 1.65:
            return (d_t, "CPT_I8_150")
        return (d_t, "CURVETQ_200" if not is_nv_fp4 else "CPT_FP8_200")

    # Default mixed-precision (dense, expert) pair when target_bpw is not explicitly pinned
    if is_nv_fp4:
        return ("E2M3", "NVFP4")
    if opt == "speed":
        return ("HI6", "HSQ4_UNIF_G8")
    if opt == "quality":
        return ("HI8", "HSQ4_GAUSS_G16")
    return ("HI8", "HSQ4_UNIF_G8")

RECIPE_DEFAULTS: Dict[str, Tuple[str, str]] = {
    "hi-i8": ("HI8", "HI4_ROW_U4"),
    "mxfp": ("E2M3", "MXFP4"),
}

DEFAULT_ABI_RECIPE: Dict[str, Tuple[str, str]] = {
    # (dense_trunk_and_lm_head_tier, routed_expert_tier)
    "canonical": ("HI8", "HI4_ROW_U4"),
    "sm12x": ("E2M3", "NVFP4"),
    "sm100": ("E2M3", "MXFP4"),
    "cdna4": ("E2M3", "MXFP4"),
    "gfx115x": ("Q6_g64", "Q4_g64"),
    "rdna4": ("HI8", "HI4_ROW_U4"),
    "cdna3": ("HI8", "HI4_ROW_U4"),
    "xe2": ("HI8", "HI4_ROW_U4"),
    "sm8x": ("HI8", "HI4_ROW_U4"),
    "sm90": ("HI8", "HI4_ROW_U4"),
    "sm70": ("E2M3", "NVFP4"),
    "nax": ("Q6_g64", "Q4_g64"),
    "msimd": ("Q6_g64", "Q4_g64"),
}

_HWIDE_TENSOR_RE = re.compile(r"(?:o_proj|shared_down|down_proj_shared|lm_head)", re.IGNORECASE)
_LAYER_IDX_RE = re.compile(r"(?:layers|blocks)\.(\d+)\.")
SIOQ_V09_SEED_BASE = 0x5109000900000001

# =============================================================================
# Bit-Exact OCP FP4 E2M1, FP6 E2M3, FP8 E4M3FN, UE8M0, FP16, BF16 Codecs
# =============================================================================

_E2M1_POS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_TABLE = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)

# Precompute all 64 OCP FP6 E2M3 values (1 sign, 2 exp bias=1, 3 mantissa)
_E2M3_TABLE: Tuple[float, ...] = tuple(
    (
        -(
            ((c & 7) * 0.125)
            if ((c >> 3) & 3) == 0
            else ((8 + (c & 7)) * (0.125 * (1 << (((c >> 3) & 3) - 1))))
        )
        if (c & 32)
        else (
            ((c & 7) * 0.125)
            if ((c >> 3) & 3) == 0
            else ((8 + (c & 7)) * (0.125 * (1 << (((c >> 3) & 3) - 1))))
        )
    )
    for c in range(64)
)
_E2M3_POS = _E2M3_TABLE[:32]


def _build_e4m3_table() -> Tuple[float, ...]:
    vals: List[float] = []
    for b in range(256):
        s = -1.0 if (b & 0x80) else 1.0
        e = (b >> 3) & 0x0F
        m = b & 0x07
        if e == 0:
            v = (m / 8.0) * (2.0 ** -6)
        elif e == 15 and m == 7:
            v = 0.0
        else:
            v = (1.0 + m / 8.0) * (2.0 ** (e - 7))
        vals.append(s * v)
    return tuple(vals)


_E4M3_TABLE = _build_e4m3_table()


def f32_to_f16_bits(x: float) -> int:
    if not math.isfinite(x):
        return 0
    if x > 65504.0:
        x = 65504.0
    elif x < -65504.0:
        x = -65504.0
    return struct.unpack("<H", struct.pack("<e", x))[0]


def f16_bits_to_f32(h: int) -> float:
    return struct.unpack("<e", struct.pack("<H", h & 0xFFFF))[0]


def f32_to_bf16_bits(x: float) -> int:
    if not math.isfinite(x):
        return 0
    u = struct.unpack("<I", struct.pack("<f", x))[0]
    if (u & 0x7FFFFFFF) == 0:
        return 0
    lsb = (u >> 16) & 1
    return ((u + 0x7FFF + lsb) >> 16) & 0xFFFF


def bf16_bytes_to_f32_list(raw: bytes) -> List[float]:
    n = len(raw) // 2
    u16s = struct.unpack(f"<{n}H", raw)
    u32s = struct.pack(f"<{n}I", *((h << 16) for h in u16s))
    return list(struct.unpack(f"<{n}f", u32s))


def f32_list_to_bf16_bytes(vals: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vals)}H", *(f32_to_bf16_bits(v) for v in vals))


def _quant_e2m1_nib(val: float) -> int:
    sgn = 8 if val < 0.0 else 0
    av = -val if val < 0.0 else val
    # Midpoints between {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
    if av < 0.25:
        c = 0
    elif av < 0.75:
        c = 1
    elif av < 1.25:
        c = 2
    elif av < 1.75:
        c = 3
    elif av < 2.5:
        c = 4
    elif av < 3.5:
        c = 5
    elif av < 5.0:
        c = 6
    else:
        c = 7
    return sgn | c if c != 0 else 0


def _quant_e2m3_code6(val: float) -> int:
    sgn = 32 if val < 0.0 else 0
    av = -val if val < 0.0 else val
    if av >= 7.5:
        return sgn | 31
    # Binary / direct lookup into monotonic 32-entry _E2M3_POS
    # E2M3 spacing: 0..2 step 0.125 (codes 0..16), 2..4 step 0.25 (16..24), 4..7.5 step 0.5 (24..31)
    if av <= 2.0:
        c = int(round(av * 8.0))
    elif av <= 4.0:
        c = 16 + int(round((av - 2.0) * 4.0))
    else:
        c = 24 + int(round((av - 4.0) * 2.0))
    if c > 31:
        c = 31
    return (sgn | c) if c != 0 else 0


def _quant_e4m3fn_byte(val: float) -> int:
    if not math.isfinite(val) or val == 0.0:
        return 0
    sgn = 0x80 if val < 0.0 else 0
    av = -val if val < 0.0 else val
    if av >= 448.0:
        return sgn | 0x7E  # max finite E4M3FN = 448.0 (e=15, m=6)
    if av < 2.0 ** -6:
        m = int(round(av * 512.0))
        if m <= 0:
            return 0
        if m >= 8:
            return sgn | (1 << 3)
        return sgn | m
    mant, exp = math.frexp(av)  # av = mant * 2^exp, mant in [0.5, 1.0)
    e = exp - 1                 # unbiased exponent in [-6, 8]
    m_f = (mant * 2.0 - 1.0) * 8.0
    m = int(round(m_f))
    if m >= 8:
        m = 0
        e += 1
    biased = e + 7
    if biased >= 15 and m >= 7:
        return sgn | 0x7E
    if biased > 15:
        return sgn | 0x7E
    if biased <= 0:
        return sgn | max(1, m)
    return sgn | (biased << 3) | (m & 7)


def _ue8m0_from_scale(scale: float) -> Tuple[int, float]:
    if scale <= 0.0 or not math.isfinite(scale):
        return 127, 1.0
    # Choose smallest power-of-2 >= scale so scaled values stay within representable range
    exp = int(math.ceil(math.log2(scale)))
    biased = max(1, min(254, exp + 127))
    return biased, math.ldexp(1.0, biased - 127)


# =============================================================================
# Tier Quantizers & Dequantizers (Bit-Exact to CUDA sm12x & HIP gfx115x Kernels)
# =============================================================================

def pack_nvfp4(vals: Sequence[float], rows: int, cols: int) -> Tuple[bytes, bytes, bytes]:
    """Pack [rows, cols] (cols % 16 == 0) into OCP NVFP4:
    data = packed E2M1 nibbles [rows, cols/2],
    scales = E4M3FN per-16 [rows, cols/16],
    aux = global float32 tensor scale (4 bytes).
    """
    if cols % 16 != 0:
        raise ValueError(f"NVFP4 requires cols % 16 == 0, got {cols}")
    global_max = 0.0
    for v in vals:
        av = abs(v)
        if math.isfinite(av) and av > global_max:
            global_max = av
    # Global tensor scale puts max block scale cleanly inside E4M3FN range (<= 448.0)
    # Each block scale represents (block_max / 6.0) / tensor_scale
    tensor_scale = (global_max / (6.0 * 256.0)) if global_max > 0.0 else 1.0
    if tensor_scale < 1e-12:
        tensor_scale = 1.0

    codes = bytearray(rows * (cols // 2))
    scales = bytearray(rows * (cols // 16))
    n_blk = cols // 16

    for r in range(rows):
        row_base = r * cols
        c_row = r * (cols // 2)
        s_row = r * n_blk
        for b in range(n_blk):
            k0 = row_base + b * 16
            bmax = 0.0
            for i in range(16):
                av = abs(vals[k0 + i])
                if math.isfinite(av) and av > bmax:
                    bmax = av
            raw_sc = (bmax / 6.0) / tensor_scale if bmax > 0.0 else 0.0
            sc_b = _quant_e4m3fn_byte(raw_sc) if raw_sc > 0.0 else 0
            sc_eff = _E4M3_TABLE[sc_b] * tensor_scale
            scales[s_row + b] = sc_b
            inv_sc = (1.0 / sc_eff) if sc_eff > 0.0 else 0.0
            c_off = c_row + b * 8
            for i in range(8):
                n0 = _quant_e2m1_nib(vals[k0 + 2 * i] * inv_sc)
                n1 = _quant_e2m1_nib(vals[k0 + 2 * i + 1] * inv_sc)
                codes[c_off + i] = n0 | (n1 << 4)

    aux = struct.pack("<f", tensor_scale)
    return bytes(codes), bytes(scales), aux


def dequant_nvfp4(codes: bytes, scales: bytes, aux: bytes, rows: int, cols: int) -> List[float]:
    tensor_scale = struct.unpack("<f", aux[:4])[0] if len(aux) >= 4 else 1.0
    n_blk = cols // 16
    out = [0.0] * (rows * cols)
    for r in range(rows):
        for b in range(n_blk):
            sc = _E4M3_TABLE[scales[r * n_blk + b]] * tensor_scale
            c_off = r * (cols // 2) + b * 8
            o_off = r * cols + b * 16
            for i in range(8):
                by = codes[c_off + i]
                out[o_off + 2 * i] = _E2M1_TABLE[by & 0xF] * sc
                out[o_off + 2 * i + 1] = _E2M1_TABLE[by >> 4] * sc
    return out


def pack_fp6_e2m3(vals: Sequence[float], rows: int, cols: int) -> Tuple[bytes, bytes]:
    """Pack [rows, cols] (cols % 32 == 0) into OCP FP6 E2M3 (6.25 bpw):
    data = packed 6-bit codes (3 B per 4 weights),
    scales = per-32 UE8M0 bytes.
    """
    if cols % 32 != 0:
        raise ValueError(f"FP6 E2M3 requires cols % 32 == 0, got {cols}")
    row_code_bytes = (cols // 4) * 3
    n_blk = cols // 32
    codes = bytearray(rows * row_code_bytes)
    scales = bytearray(rows * n_blk)

    for r in range(rows):
        row_base = r * cols
        c_row = r * row_code_bytes
        s_row = r * n_blk
        for b in range(n_blk):
            k0 = row_base + b * 32
            bmax = 0.0
            for i in range(32):
                av = abs(vals[k0 + i])
                if math.isfinite(av) and av > bmax:
                    bmax = av
            e_byte, sc_eff = _ue8m0_from_scale(bmax / 7.5) if bmax > 0.0 else (127, 1.0)
            scales[s_row + b] = e_byte
            inv_sc = 1.0 / sc_eff
            c_off = c_row + b * 24
            for g in range(8):
                c0 = _quant_e2m3_code6(vals[k0 + 4 * g + 0] * inv_sc)
                c1 = _quant_e2m3_code6(vals[k0 + 4 * g + 1] * inv_sc)
                c2 = _quant_e2m3_code6(vals[k0 + 4 * g + 2] * inv_sc)
                c3 = _quant_e2m3_code6(vals[k0 + 4 * g + 3] * inv_sc)
                bits24 = c0 | (c1 << 6) | (c2 << 12) | (c3 << 18)
                codes[c_off + 3 * g + 0] = bits24 & 0xFF
                codes[c_off + 3 * g + 1] = (bits24 >> 8) & 0xFF
                codes[c_off + 3 * g + 2] = (bits24 >> 16) & 0xFF

    return bytes(codes), bytes(scales)


def dequant_fp6_e2m3(codes: bytes, scales: bytes, rows: int, cols: int) -> List[float]:
    row_code_bytes = (cols // 4) * 3
    n_blk = cols // 32
    out = [0.0] * (rows * cols)
    for r in range(rows):
        for b in range(n_blk):
            sc = math.ldexp(1.0, scales[r * n_blk + b] - 127)
            c_off = r * row_code_bytes + b * 24
            o_off = r * cols + b * 32
            for g in range(8):
                bits24 = (
                    codes[c_off + 3 * g + 0]
                    | (codes[c_off + 3 * g + 1] << 8)
                    | (codes[c_off + 3 * g + 2] << 16)
                )
                out[o_off + 4 * g + 0] = _E2M3_TABLE[bits24 & 0x3F] * sc
                out[o_off + 4 * g + 1] = _E2M3_TABLE[(bits24 >> 6) & 0x3F] * sc
                out[o_off + 4 * g + 2] = _E2M3_TABLE[(bits24 >> 12) & 0x3F] * sc
                out[o_off + 4 * g + 3] = _E2M3_TABLE[(bits24 >> 18) & 0x3F] * sc
    return out


def pack_affine_q4_g64(vals: Sequence[float], rows: int, cols: int) -> Tuple[bytes, bytes]:
    """Pack [rows, cols] (cols % 64 == 0) into 4-bit unsigned affine g64 (4.50 bpw):
    data = packed nibbles [rows, cols/2],
    scales = interleaved (fp16 scale, fp16 bias) uint32 pairs [rows, cols/64].
    """
    if cols % 64 != 0:
        raise ValueError(f"Q4_g64 requires cols % 64 == 0, got {cols}")
    n_grp = cols // 64
    codes = bytearray(rows * (cols // 2))
    scales = bytearray(rows * n_grp * 4)

    for r in range(rows):
        row_base = r * cols
        c_row = r * (cols // 2)
        for g in range(n_grp):
            k0 = row_base + g * 64
            vmin = vals[k0]
            vmax = vals[k0]
            for i in range(1, 64):
                v = vals[k0 + i]
                if v < vmin:
                    vmin = v
                if v > vmax:
                    vmax = v
            bi_h = f32_to_f16_bits(vmin)
            bi = f16_bits_to_f32(bi_h)
            span = vmax - bi
            sc_raw = span / 15.0 if span > 0.0 else 0.0
            sc_h = f32_to_f16_bits(sc_raw)
            sc = f16_bits_to_f32(sc_h)
            struct.pack_into("<HH", scales, (r * n_grp + g) * 4, sc_h, bi_h)
            inv_sc = (1.0 / sc) if sc > 0.0 else 0.0
            c_off = c_row + g * 32
            for i in range(32):
                q0 = max(0, min(15, int(round((vals[k0 + 2 * i] - bi) * inv_sc))))
                q1 = max(0, min(15, int(round((vals[k0 + 2 * i + 1] - bi) * inv_sc))))
                codes[c_off + i] = q0 | (q1 << 4)

    return bytes(codes), bytes(scales)


def dequant_affine_q4_g64(codes: bytes, scales: bytes, rows: int, cols: int) -> List[float]:
    n_grp = cols // 64
    out = [0.0] * (rows * cols)
    for r in range(rows):
        for g in range(n_grp):
            sc_h, bi_h = struct.unpack_from("<HH", scales, (r * n_grp + g) * 4)
            sc = f16_bits_to_f32(sc_h)
            bi = f16_bits_to_f32(bi_h)
            c_off = r * (cols // 2) + g * 32
            o_off = r * cols + g * 64
            for i in range(32):
                by = codes[c_off + i]
                out[o_off + 2 * i] = sc * (by & 0xF) + bi
                out[o_off + 2 * i + 1] = sc * (by >> 4) + bi
    return out


def pack_affine_q6_g64(vals: Sequence[float], rows: int, cols: int) -> Tuple[bytes, bytes]:
    """Pack [rows, cols] (cols % 64 == 0) into 6-bit unsigned affine g64 (6.50 bpw):
    data = packed 6-bit codes (3 B per 4 weights),
    scales = interleaved (fp16 scale, fp16 bias) uint32 pairs [rows, cols/64].
    """
    if cols % 64 != 0:
        raise ValueError(f"Q6_g64 requires cols % 64 == 0, got {cols}")
    n_grp = cols // 64
    row_code_bytes = (cols // 4) * 3
    codes = bytearray(rows * row_code_bytes)
    scales = bytearray(rows * n_grp * 4)

    for r in range(rows):
        row_base = r * cols
        c_row = r * row_code_bytes
        for g in range(n_grp):
            k0 = row_base + g * 64
            vmin = vals[k0]
            vmax = vals[k0]
            for i in range(1, 64):
                v = vals[k0 + i]
                if v < vmin:
                    vmin = v
                if v > vmax:
                    vmax = v
            bi_h = f32_to_f16_bits(vmin)
            bi = f16_bits_to_f32(bi_h)
            span = vmax - bi
            sc_raw = span / 63.0 if span > 0.0 else 0.0
            sc_h = f32_to_f16_bits(sc_raw)
            sc = f16_bits_to_f32(sc_h)
            struct.pack_into("<HH", scales, (r * n_grp + g) * 4, sc_h, bi_h)
            inv_sc = (1.0 / sc) if sc > 0.0 else 0.0
            c_off = c_row + g * 48
            for i in range(16):
                q0 = max(0, min(63, int(round((vals[k0 + 4 * i + 0] - bi) * inv_sc))))
                q1 = max(0, min(63, int(round((vals[k0 + 4 * i + 1] - bi) * inv_sc))))
                q2 = max(0, min(63, int(round((vals[k0 + 4 * i + 2] - bi) * inv_sc))))
                q3 = max(0, min(63, int(round((vals[k0 + 4 * i + 3] - bi) * inv_sc))))
                bits24 = q0 | (q1 << 6) | (q2 << 12) | (q3 << 18)
                codes[c_off + 3 * i + 0] = bits24 & 0xFF
                codes[c_off + 3 * i + 1] = (bits24 >> 8) & 0xFF
                codes[c_off + 3 * i + 2] = (bits24 >> 16) & 0xFF

    return bytes(codes), bytes(scales)


def dequant_affine_q6_g64(codes: bytes, scales: bytes, rows: int, cols: int) -> List[float]:
    n_grp = cols // 64
    row_code_bytes = (cols // 4) * 3
    out = [0.0] * (rows * cols)
    for r in range(rows):
        for g in range(n_grp):
            sc_h, bi_h = struct.unpack_from("<HH", scales, (r * n_grp + g) * 4)
            sc = f16_bits_to_f32(sc_h)
            bi = f16_bits_to_f32(bi_h)
            c_off = r * row_code_bytes + g * 48
            o_off = r * cols + g * 64
            for i in range(16):
                bits24 = (
                    codes[c_off + 3 * i + 0]
                    | (codes[c_off + 3 * i + 1] << 8)
                    | (codes[c_off + 3 * i + 2] << 16)
                )
                out[o_off + 4 * i + 0] = sc * (bits24 & 0x3F) + bi
                out[o_off + 4 * i + 1] = sc * ((bits24 >> 6) & 0x3F) + bi
                out[o_off + 4 * i + 2] = sc * ((bits24 >> 12) & 0x3F) + bi
                out[o_off + 4 * i + 3] = sc * ((bits24 >> 18) & 0x3F) + bi
    return out


def pack_mxfp8(vals: Sequence[float], rows: int, cols: int) -> Tuple[bytes, bytes]:
    """Pack [rows, cols] (cols % 32 == 0) into OCP MXFP8 (E4M3FN + per-32 UE8M0, 8.25 bpw)."""
    if cols % 32 != 0:
        raise ValueError(f"MXFP8 requires cols % 32 == 0, got {cols}")
    n_blk = cols // 32
    codes = bytearray(rows * cols)
    scales = bytearray(rows * n_blk)
    for r in range(rows):
        row_base = r * cols
        s_row = r * n_blk
        for b in range(n_blk):
            k0 = row_base + b * 32
            bmax = 0.0
            for i in range(32):
                av = abs(vals[k0 + i])
                if math.isfinite(av) and av > bmax:
                    bmax = av
            e_byte, sc_eff = _ue8m0_from_scale(bmax / 448.0) if bmax > 0.0 else (127, 1.0)
            scales[s_row + b] = e_byte
            inv_sc = 1.0 / sc_eff
            for i in range(32):
                codes[k0 + i] = _quant_e4m3fn_byte(vals[k0 + i] * inv_sc)
    return bytes(codes), bytes(scales)


def dequant_mxfp8(codes: bytes, scales: bytes, rows: int, cols: int) -> List[float]:
    n_blk = cols // 32
    out = [0.0] * (rows * cols)
    for r in range(rows):
        for b in range(n_blk):
            sc = math.ldexp(1.0, scales[r * n_blk + b] - 127)
            k0 = r * cols + b * 32
            for i in range(32):
                out[k0 + i] = _E4M3_TABLE[codes[k0 + i]] * sc
    return out


def pack_mxfp4(vals: Sequence[float], rows: int, cols: int) -> Tuple[bytes, bytes]:
    """Pack [rows, cols] (cols % 32 == 0) into portable OCP MXFP4 (4.25 bpw):
    data = packed E2M1 nibbles [rows, cols/2],
    scales = per-32 UE8M0 bytes [rows, cols/32]."""
    if cols % 32 != 0:
        raise ValueError(f"MXFP4 requires cols % 32 == 0, got {cols}")
    n_blk = cols // 32
    codes = bytearray(rows * (cols // 2))
    scales = bytearray(rows * n_blk)
    for r in range(rows):
        row_base = r * cols
        c_row = r * (cols // 2)
        s_row = r * n_blk
        for b in range(n_blk):
            k0 = row_base + b * 32
            bmax = 0.0
            for i in range(32):
                av = abs(vals[k0 + i])
                if math.isfinite(av) and av > bmax:
                    bmax = av
            e_byte, sc_eff = _ue8m0_from_scale(bmax / 6.0) if bmax > 0.0 else (127, 1.0)
            scales[s_row + b] = e_byte
            inv_sc = 1.0 / sc_eff
            c_off = c_row + b * 16
            for i in range(16):
                n0 = _quant_e2m1_nib(vals[k0 + 2 * i] * inv_sc)
                n1 = _quant_e2m1_nib(vals[k0 + 2 * i + 1] * inv_sc)
                codes[c_off + i] = n0 | (n1 << 4)
    return bytes(codes), bytes(scales)


def dequant_mxfp4(codes: bytes, scales: bytes, rows: int, cols: int) -> List[float]:
    n_blk = cols // 32
    out = [0.0] * (rows * cols)
    for r in range(rows):
        for b in range(n_blk):
            sc = math.ldexp(1.0, scales[r * n_blk + b] - 127)
            c_off = r * (cols // 2) + b * 16
            o_off = r * cols + b * 32
            for i in range(16):
                by = codes[c_off + i]
                out[o_off + 2 * i] = _E2M1_TABLE[by & 0xF] * sc
                out[o_off + 2 * i + 1] = _E2M1_TABLE[by >> 4] * sc
    return out


def _pack_hi_via_c(
    lib: ctypes.CDLL,
    vals: Sequence[float],
    rows: int,
    cols: int,
    tier_name: str,
    rot_mode: int,
    rot_seed: int,
) -> Tuple[bytes, bytes]:
    n_el = rows * cols
    f_arr = (ctypes.c_float * n_el)(*vals)
    if tier_name == "HI8":
        codes_buf = (ctypes.c_int8 * n_el)()
        sc_buf = (ctypes.c_uint16 * rows)()
        rc = lib.sioq_hi8_encode(
            f_arr, rows, cols, SIOQ_SCALE_HI_ROW_F16, rot_mode, rot_seed, codes_buf, sc_buf
        )
        if rc != 0:
            raise RuntimeError(f"sioq_hi8_encode failed: {rc}")
        return ctypes.string_at(codes_buf, n_el), ctypes.string_at(sc_buf, rows * 2)
    if tier_name == "HI6":
        code_bytes = rows * ((cols // 4) * 3)
        codes_buf = (ctypes.c_uint8 * code_bytes)()
        sc_buf = (ctypes.c_uint16 * rows)()
        rc = lib.sioq_hi6_encode(
            f_arr, rows, cols, SIOQ_SCALE_HI_ROW_F16, rot_mode, rot_seed, codes_buf, sc_buf
        )
        if rc != 0:
            raise RuntimeError(f"sioq_hi6_encode failed: {rc}")
        return ctypes.string_at(codes_buf, code_bytes), ctypes.string_at(sc_buf, rows * 2)
    if tier_name in ("HI4_ROW_U4", "HI4_G128_U4"):
        sm = SIOQ_SCALE_HI4_ROW_U4 if tier_name == "HI4_ROW_U4" else SIOQ_SCALE_HI4_G128_U4
        code_bytes = rows * (cols // 2)
        sup_count = rows if sm == SIOQ_SCALE_HI4_ROW_U4 else (rows * (cols // 128))
        scale_bytes = sup_count * 2 + rows * (cols // 32)
        codes_buf = (ctypes.c_uint8 * code_bytes)()
        sc_buf = (ctypes.c_uint8 * scale_bytes)()
        rc = lib.sioq_hi4_encode_packed(
            f_arr, rows, cols, sm, rot_mode, rot_seed, True, codes_buf, sc_buf
        )
        if rc != 0:
            raise RuntimeError(f"sioq_hi4_encode_packed({tier_name}) failed: {rc}")
        return ctypes.string_at(codes_buf, code_bytes), ctypes.string_at(sc_buf, scale_bytes)
    raise ValueError(f"Unsupported HI tier: {tier_name}")


def _pack_pop25_via_c(
    lib: ctypes.CDLL,
    conv_mod: Any,
    vals: Sequence[float],
    rows: int,
    cols: int,
    rate_q4: int,
    seed_l: int,
    seed_r: int,
    state_bits: int = 12,
    gpu_enc: Optional[Any] = None,
    h_diag: Optional[Sequence[float]] = None,
    prox_iters: int = 2,
) -> Tuple[bytes, bytes]:
    n_el = rows * cols
    f_arr = (ctypes.c_float * n_el)(*vals)
    grp_bytes = int(lib.sioq_ring128_group_bytes(rate_q4))
    out_bytes = (rows // 32) * (cols // 128) * grp_bytes
    n_tiles = (rows // 128) * (cols // 128)
    striped = (ctypes.c_uint8 * out_bytes)()
    scales = (ctypes.c_uint16 * n_tiles)()
    if gpu_enc is not None and rate_q4 in (8, 9, 10, 11, 12, 13, 14, 16):
        if h_diag is not None and len(h_diag) == cols and state_bits == 12 and hasattr(gpu_enc, "encode_matrix_p1_hessian"):
            hd_arr = (ctypes.c_float * cols)(*[float(x) for x in h_diag])
            gpu_enc.encode_matrix_p1_hessian(
                f_arr, hd_arr, rows, rows, cols, rate_q4, False, SIOQ_CB_POP25,
                prox_iters, seed_l, seed_r, striped, scales, None, compute_snr=False,
            )
            return ctypes.string_at(striped, out_bytes), ctypes.string_at(scales, n_tiles * 2)
        gpu_enc.encode_matrix_p1_ex(
            f_arr, rows, cols, rate_q4, state_bits, False, True, SIOQ_CB_POP25,
            seed_l, seed_r, striped, scales, None, compute_snr=False,
        )
        return ctypes.string_at(striped, out_bytes), ctypes.string_at(scales, n_tiles * 2)
    cfg = conv_mod.SioqTrellisCfg(
        rate_q4=rate_q4,
        state_bits=state_bits,
        codebook=SIOQ_CB_POP25,
        open_chain=False,
        max_closures=3,
        scale_override=0.0,
    )
    stats = conv_mod.SioqTrellisStats()
    rc = lib.sioq_trellis_encode_matrix(
        f_arr, rows, cols, ctypes.byref(cfg), seed_l, seed_r, striped, scales, None, ctypes.byref(stats)
    )
    if rc != 0:
        raise RuntimeError(f"sioq_trellis_encode_matrix(POP25, rate_q4={rate_q4}) failed: {rc}")
    return ctypes.string_at(striped, out_bytes), ctypes.string_at(scales, n_tiles * 2)


try:
    import numpy as _np  # type: ignore
except ImportError:
    _np = None


def _as_f32_cptr(vals: Sequence[float], n_el: int):
    """Return (owner_obj, ctypes.POINTER(c_float)) without slow Python unpacking when NumPy is available."""
    if _np is not None:
        arr = _np.ascontiguousarray(vals, dtype=_np.float32)
        if arr.size != n_el:
            arr = arr.reshape(-1)[:n_el]
        return arr, ctypes.cast(arr.ctypes.data, ctypes.POINTER(ctypes.c_float))
    f_arr = (ctypes.c_float * n_el)(*vals)
    return f_arr, f_arr


def _pack_hsq4_via_c(
    lib: ctypes.CDLL,
    vals: Sequence[float],
    rows: int,
    cols: int,
    scale_mode: int,
    rot_mode: int,
    rot_seed: int,
) -> Tuple[bytes, bytes]:
    n_el = rows * cols
    fn = lib.sioq_hsq4_encode_packed
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
    ]
    fn.restype = ctypes.c_int

    if _np is not None and rows >= 128:
        import concurrent.futures
        arr = _np.ascontiguousarray(vals, dtype=_np.float32).reshape(rows, cols)
        c_row = cols // 2
        sub_row = cols // 32
        codes_np = _np.empty((rows, c_row), dtype=_np.uint8)
        sup_np = _np.empty((rows,), dtype=_np.uint16)
        sub_np = _np.empty((rows, sub_row), dtype=_np.uint8)
        n_workers = min(max(1, os.cpu_count() or 1), 32, max(1, rows // 32))
        chunk = (rows + n_workers - 1) // n_workers

        def _worker(r0: int, r1: int) -> None:
            nr = r1 - r0
            sc_tmp = _np.empty(nr * 2 + nr * sub_row, dtype=_np.uint8)
            rc = fn(
                ctypes.cast(arr[r0:r1].ctypes.data, ctypes.POINTER(ctypes.c_float)),
                nr, cols, scale_mode, rot_mode, rot_seed,
                ctypes.cast(codes_np[r0:r1].ctypes.data, ctypes.POINTER(ctypes.c_uint8)),
                ctypes.cast(sc_tmp.ctypes.data, ctypes.POINTER(ctypes.c_uint8)),
            )
            if rc != 0:
                raise RuntimeError(f"sioq_hsq4_encode_packed(mode={scale_mode}) failed: {rc}")
            sup_np[r0:r1] = _np.frombuffer(sc_tmp[: nr * 2], dtype=_np.uint16)
            sub_np[r0:r1] = sc_tmp[nr * 2 :].reshape(nr, sub_row)

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(_worker, r0, min(rows, r0 + chunk)) for r0 in range(0, rows, chunk)]
            for fut in futs:
                fut.result()
        return codes_np.tobytes(), sup_np.tobytes() + sub_np.tobytes()

    _owner, f_ptr = _as_f32_cptr(vals, n_el)
    c_len = rows * (cols // 2)
    s_len = rows * 2 + rows * (cols // 32)
    codes = (ctypes.c_uint8 * c_len)()
    scales = (ctypes.c_uint8 * s_len)()
    rc = fn(f_ptr, rows, cols, scale_mode, rot_mode, rot_seed, codes, scales)
    if rc != 0:
        raise RuntimeError(f"sioq_hsq4_encode_packed(mode={scale_mode}) failed: {rc}")
    return ctypes.string_at(codes, c_len), ctypes.string_at(scales, s_len)


def _pack_prq_via_c(
    lib: ctypes.CDLL,
    vals: Sequence[float],
    rows: int,
    cols: int,
    fp4_mode: bool,
    rot_mode: int,
    rot_seed: int,
    search_seeds: int = 2048,
) -> Tuple[bytes, bytes]:
    n_el = rows * cols
    fn = lib.sioq_prq_encode_fp4 if fp4_mode else lib.sioq_prq_encode_i8
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_int, ctypes.c_uint64, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16),
    ]
    fn.restype = ctypes.c_int
    if _np is not None and rows >= 64:
        import concurrent.futures
        arr = _np.ascontiguousarray(vals, dtype=_np.float32).reshape(rows, cols)
        seeds_np = _np.empty((rows, cols // 8), dtype=_np.uint16)
        scales_np = _np.empty((rows,), dtype=_np.uint16)
        n_workers = min(max(1, os.cpu_count() or 1), 32, max(1, rows // 16))
        chunk = (rows + n_workers - 1) // n_workers

        def _worker(r0: int, r1: int) -> None:
            rc = fn(
                ctypes.cast(arr[r0:r1].ctypes.data, ctypes.POINTER(ctypes.c_float)),
                r1 - r0, cols, rot_mode, rot_seed, search_seeds,
                ctypes.cast(seeds_np[r0:r1].ctypes.data, ctypes.POINTER(ctypes.c_uint16)),
                ctypes.cast(scales_np[r0:r1].ctypes.data, ctypes.POINTER(ctypes.c_uint16)),
            )
            if rc != 0:
                raise RuntimeError(f"sioq_prq_encode({'fp4' if fp4_mode else 'i8'}) failed: {rc}")

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(_worker, r0, min(rows, r0 + chunk)) for r0 in range(0, rows, chunk)]
            for fut in futs:
                fut.result()
        return seeds_np.tobytes(), scales_np.tobytes()

    _owner, f_ptr = _as_f32_cptr(vals, n_el)
    n_seeds_out = rows * (cols // 8)
    seeds = (ctypes.c_uint16 * n_seeds_out)()
    scales = (ctypes.c_uint16 * rows)()
    rc = fn(f_ptr, rows, cols, rot_mode, rot_seed, search_seeds, seeds, scales)
    if rc != 0:
        raise RuntimeError(f"sioq_prq_encode({'fp4' if fp4_mode else 'i8'}) failed: {rc}")
    return ctypes.string_at(seeds, n_seeds_out * 2), ctypes.string_at(scales, rows * 2)


def _pack_l0_bf16_top3_via_c(
    lib: ctypes.CDLL,
    bf16_raw: bytes,
) -> Tuple[bytes, bytes]:
    n_elems = len(bf16_raw) // 2
    in_arr = (ctypes.c_uint16 * n_elems).from_buffer_copy(bf16_raw)
    max_fn = lib.sioq_l0_bf16_top3_max_exp_bytes
    max_fn.argtypes = [ctypes.c_size_t]
    max_fn.restype = ctypes.c_size_t
    exp_cap = int(max_fn(n_elems))
    raw_sm = (ctypes.c_uint8 * n_elems)()
    exp_stream = (ctypes.c_uint8 * exp_cap)()
    out_exp_len = ctypes.c_size_t(0)
    enc_fn = lib.sioq_l0_bf16_top3_encode
    enc_fn.argtypes = [
        ctypes.POINTER(ctypes.c_uint16), ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t),
    ]
    enc_fn.restype = ctypes.c_int
    rc = enc_fn(in_arr, n_elems, raw_sm, exp_stream, exp_cap, ctypes.byref(out_exp_len))
    if rc != 0:
        raise RuntimeError(f"sioq_l0_bf16_top3_encode failed: {rc}")
    return ctypes.string_at(raw_sm, n_elems), ctypes.string_at(exp_stream, int(out_exp_len.value))


def _pack_trellis_v093_via_c(
    lib: ctypes.CDLL,
    conv_mod: Any,
    vals: Sequence[float],
    rows: int,
    cols: int,
    rate_q4: int,
    codebook: int,
    norot_curvetq: bool,
    seed_l: int,
    seed_r: int,
    state_bits: int = 12,
    h_diag: Optional[Sequence[float]] = None,
) -> Tuple[bytes, bytes]:
    n_el = rows * cols
    _owner, f_ptr = _as_f32_cptr(vals, n_el)
    grp_bytes = int(lib.sioq_ring128_group_bytes(rate_q4))
    out_bytes = (rows // 32) * (cols // 128) * grp_bytes
    n_tiles = (rows // 128) * (cols // 128)
    striped = (ctypes.c_uint8 * out_bytes)()
    scales = (ctypes.c_uint16 * n_tiles)()
    cfg = conv_mod.SioqTrellisCfg(
        rate_q4=rate_q4,
        state_bits=state_bits,
        codebook=codebook,
        open_chain=False,
        max_closures=3,
        scale_override=0.0,
    )
    stats = conv_mod.SioqTrellisStats()
    if norot_curvetq:
        hd_arr = (ctypes.c_float * cols)(*[float(x) for x in h_diag]) if (h_diag is not None and len(h_diag) == cols) else None
        fn = lib.sioq_trellis_encode_matrix_curvetq
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(conv_mod.SioqTrellisCfg),
            ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(conv_mod.SioqTrellisStats),
        ]
        fn.restype = ctypes.c_int
        rc = fn(f_ptr, hd_arr, rows, cols, ctypes.byref(cfg), striped, scales, ctypes.byref(stats))
        if rc != 0:
            raise RuntimeError(f"sioq_trellis_encode_matrix_curvetq failed: {rc}")
    else:
        rc = lib.sioq_trellis_encode_matrix(
            f_ptr, rows, cols, ctypes.byref(cfg), seed_l, seed_r, striped, scales, None, ctypes.byref(stats)
        )
        if rc != 0:
            raise RuntimeError(f"sioq_trellis_encode_matrix(cb={codebook}, rate_q4={rate_q4}) failed: {rc}")
    return ctypes.string_at(striped, out_bytes), ctypes.string_at(scales, n_tiles * 2)


def _pack_nvfp4_osfp4_via_c(
    lib: ctypes.CDLL,
    vals: Sequence[float],
    rows: int,
    cols: int,
    h_diag: Optional[Sequence[float]] = None,
    use_osfp4_smooth: bool = False,
) -> Tuple[bytes, bytes, bytes]:
    n_el = rows * cols
    _owner, f_ptr = _as_f32_cptr(vals, n_el)
    hd_arr = (ctypes.c_float * cols)(*[float(x) for x in h_diag]) if (h_diag is not None and len(h_diag) == cols) else None
    c_len = rows * (cols // 2)
    s_len = rows * (cols // 16)
    codes = (ctypes.c_uint8 * c_len)()
    scales = (ctypes.c_uint8 * s_len)()
    t_scale = ctypes.c_float(1.0)
    fn = lib.sioq_nvfp4_osfp4_encode
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_bool,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ]
    fn.restype = ctypes.c_int
    rc = fn(f_ptr, hd_arr, rows, cols, bool(use_osfp4_smooth), codes, scales, ctypes.byref(t_scale), None)
    if rc != 0:
        raise RuntimeError(f"sioq_nvfp4_osfp4_encode failed: {rc}")
    return ctypes.string_at(codes, c_len), ctypes.string_at(scales, s_len), struct.pack("<f", float(t_scale.value))


# =============================================================================
# Sensitivity-Aware Tier Selection & Streaming Safetensors -> .sioq Packer
# =============================================================================

_SENSITIVE_RE = re.compile(
    r"(?:norm|router|gate\.weight|sink|bias|embed_tokens|rotary|inv_freq|a_log|dt_bias|conv1d)",
    re.IGNORECASE,
)
_EXPERT_RE = re.compile(
    r"(?:experts\.|switch_mlp\.|block_sparse_moe\.experts)",
    re.IGNORECASE,
)


def classify_tensor_tier(
    name: str,
    shape: Sequence[int],
    dense_tier: str,
    expert_tier: str,
) -> str:
    """Enforce SiOQ v0.9 packaging rules:
    - 1D tensors, norms, routers, sinks, biases, embeddings -> BF16 passthrough.
    - lm_head -> >= 6 bpw floor (never < 6 bpw).
    - Routed MoE experts -> expert_tier (if shape divisible by block size).
    - Dense linear projections -> dense_tier (if shape divisible by block size).
    """
    if len(shape) < 2 or _SENSITIVE_RE.search(name):
        return "BF16"
    rows = 1
    for d in shape[:-1]:
        rows *= int(d)
    cols = int(shape[-1])
    target = expert_tier if _EXPERT_RE.search(name) else dense_tier
    if "lm_head" in name.lower() and (
        target in ("HI4_ROW_U4", "HI4_G128_U4", "HSQ4_UNIF_G8", "HSQ4_GAUSS_G16", "NVFP4", "MXFP4", "Q4_g64", "PRQ_I8", "PRQ_FP4")
        or target.startswith(("POP25_", "CPT_", "CURVETQ_"))
    ):
        target = "HI8" if target.startswith(("HI", "HSQ", "POP", "CPT", "CURVETQ", "PRQ_I8")) else "E2M3"
    if target in ("HI8", "HI6", "HI4_ROW_U4", "HI4_G128_U4", "HSQ4_UNIF_G8", "HSQ4_GAUSS_G16") and (cols % 128 != 0):
        return "BF16"
    if (target.startswith(("POP25_", "CPT_", "CURVETQ_"))) and (rows % 128 != 0 or cols % 128 != 0):
        return "BF16"
    if target in ("PRQ_I8", "PRQ_FP4") and (cols % 8 != 0):
        return "BF16"
    if target in ("Q4_g64", "Q6_g64") and (cols % 64 != 0):
        return "BF16"
    if target in ("E2M3", "MXFP8", "MXFP4") and (cols % 32 != 0):
        return "BF16"
    if target == "NVFP4" and (cols % 16 != 0):
        return "BF16"
    return target


def _iter_safetensors_files(input_path: Union[str, Path]) -> List[Path]:
    p = Path(input_path)
    if p.is_file():
        return [p]
    if p.is_dir():
        files = sorted(p.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"No .safetensors files found in {p}")
        return files
    raise FileNotFoundError(f"Input path does not exist: {p}")


def _stream_safetensors_file(sf_path: Path) -> Iterator[Tuple[str, str, List[int], bytes]]:
    with open(sf_path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        data_start = 8 + hdr_len
        for name, info in hdr.items():
            if name == "__metadata__":
                continue
            dtype = info["dtype"]
            shape = [int(x) for x in info["shape"]]
            off0, off1 = info["data_offsets"]
            f.seek(data_start + off0)
            raw = f.read(off1 - off0)
            yield name, dtype, shape, raw


def _raw_to_f32_list(dtype: str, raw: bytes) -> List[float]:
    if dtype == "F32":
        n = len(raw) // 4
        return list(struct.unpack(f"<{n}f", raw))
    if dtype == "F16":
        n = len(raw) // 2
        return list(struct.unpack(f"<{n}e", raw))
    if dtype == "BF16":
        return bf16_bytes_to_f32_list(raw)
    raise ValueError(f"Unsupported float tensor dtype for quantization: {dtype}")


def _tensor_layer_key(name: str) -> int:
    m = _LAYER_IDX_RE.search(name)
    return int(m.group(1)) if m else -1


def _part_paths(parts_dir: Path, name: str) -> Tuple[Path, Path]:
    key = hashlib.sha256(name.encode("utf-8")).hexdigest()[:24]
    return parts_dir / f"{key}.json", parts_dir / f"{key}.bin"


def _save_tensor_part_atomic(
    parts_dir: Path,
    name: str,
    tier_name: str,
    shape: Sequence[int],
    state_bits: int,
    desc: Any,
    data_b: bytes,
    scale_b: bytes,
    aux_b: bytes,
) -> None:
    parts_dir.mkdir(parents=True, exist_ok=True)
    meta_p, bin_p = _part_paths(parts_dir, name)
    desc_bytes = bytes(desc)
    h = hashlib.sha256()
    h.update(desc_bytes)
    h.update(data_b)
    h.update(scale_b)
    h.update(aux_b)
    payload_sha = h.hexdigest()

    tmp_bin = parts_dir / f".{bin_p.name}.{os.getpid()}.tmp"
    with open(tmp_bin, "wb") as fb:
        fb.write(data_b)
        fb.write(scale_b)
        fb.write(aux_b)
        fb.flush()
        os.fsync(fb.fileno())
    os.replace(tmp_bin, bin_p)

    meta = {
        "name": name,
        "tier": tier_name,
        "shape": [int(x) for x in shape],
        "state_bits": int(state_bits),
        "desc_hex": desc_bytes.hex(),
        "data_len": len(data_b),
        "scale_len": len(scale_b),
        "aux_len": len(aux_b),
        "payload_sha256": payload_sha,
    }
    tmp_meta = parts_dir / f".{meta_p.name}.{os.getpid()}.tmp"
    with open(tmp_meta, "w", encoding="utf-8") as fm:
        json.dump(meta, fm, sort_keys=True)
        fm.flush()
        os.fsync(fm.fileno())
    os.replace(tmp_meta, meta_p)


def _load_tensor_part_if_valid(
    parts_dir: Path,
    conv_mod: Any,
    name: str,
    tier_name: str,
    shape: Sequence[int],
    state_bits: int,
) -> Optional[Tuple[Any, bytes, bytes, bytes]]:
    meta_p, bin_p = _part_paths(parts_dir, name)
    if not (meta_p.is_file() and bin_p.is_file()):
        return None
    try:
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if (
            meta.get("name") != name
            or meta.get("tier") != tier_name
            or meta.get("shape") != [int(x) for x in shape]
            or int(meta.get("state_bits", 12)) != int(state_bits)
        ):
            return None
        desc_bytes = bytes.fromhex(meta["desc_hex"])
        if len(desc_bytes) != ctypes.sizeof(conv_mod.SioqTensorDesc):
            return None
        d_len = int(meta["data_len"])
        s_len = int(meta["scale_len"])
        a_len = int(meta["aux_len"])
        blob = bin_p.read_bytes()
        if len(blob) != d_len + s_len + a_len:
            return None
        data_b = blob[:d_len]
        scale_b = blob[d_len : d_len + s_len]
        aux_b = blob[d_len + s_len :]
        h = hashlib.sha256()
        h.update(desc_bytes)
        h.update(data_b)
        h.update(scale_b)
        h.update(aux_b)
        if h.hexdigest() != meta.get("payload_sha256"):
            return None
        desc = conv_mod.SioqTensorDesc.from_buffer_copy(desc_bytes)
        return desc, data_b, scale_b, aux_b
    except Exception:
        return None


def parse_only_layers(spec: Optional[str]) -> Optional[Set[int]]:
    """Parse comma-separated layer IDs / ranges (e.g. '-1,0-7,12') into a set of ints."""
    if not spec:
        return None
    out: Set[int] = set()
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if tok == "-1":
            out.add(-1)
        elif "-" in tok and not tok.startswith("-"):
            a, b = tok.split("-", 1)
            for idx in range(int(a), int(b) + 1):
                out.add(idx)
        else:
            out.add(int(tok))
    return out


def pack_safetensors_model_to_sioq(
    input_path: Union[str, Path],
    output_dir: Union[str, Path],
    abi: str = "sm12x",
    recipe: Optional[str] = None,
    dense_tier: Optional[str] = None,
    expert_tier: Optional[str] = None,
    shard_gib: float = 16.0,
    verify: bool = True,
    lib_path: Optional[Union[str, Path]] = None,
    quiet: bool = False,
    work_dir: Optional[Union[str, Path]] = None,
    resume: bool = False,
    stage_only: bool = False,
    only_layers: Optional[Set[int]] = None,
    state_bits: int = 12,
    use_gpu: bool = False,
    hessian_diag_path: Optional[Union[str, Path]] = None,
    heal_scales_out: Optional[Union[str, Path]] = None,
    optimize: Optional[str] = None,
    target_bpw: Optional[float] = None,
) -> Dict[str, Any]:
    """Stream one or more safetensors files into a page-aligned v0.9.3 .sioq container
    for target silicon ABI (`canonical`, `nax`, `sm12x`, `gfx115x`, ...) with
    optional `--optimize speed|quality|both` and `--target-bpw`, library-computed
    `weights_sha256`, CRC32C verification, optional atomic per-tensor resumable staging,
    optional GPU 12b/16b Viterbi + LS scale refit, diagonal-Hessian calibration,
    and `.sioq-scales` healing."""
    import sioq_convert as conv

    if abi not in ABI_NAME_TO_ENUM:
        raise ValueError(f"Unsupported ABI '{abi}'. Choose from {sorted(ABI_NAME_TO_ENUM.keys())}")
    if state_bits not in (12, 16):
        raise ValueError(f"Unsupported state_bits={state_bits}; choose 12 or 16")
    if stage_only and work_dir is None:
        raise ValueError("--stage-only requires --work-dir")
    abi_enum = ABI_NAME_TO_ENUM[abi]
    if optimize is not None:
        def_dense, def_expert = select_packing_tiers(optimize, abi=abi, target_bpw=target_bpw)
    elif recipe is not None:
        if recipe not in RECIPE_DEFAULTS:
            raise ValueError(f"Unsupported recipe '{recipe}'. Choose from {sorted(RECIPE_DEFAULTS)}")
        def_dense, def_expert = RECIPE_DEFAULTS[recipe]
    else:
        def_dense, def_expert = DEFAULT_ABI_RECIPE[abi]
    d_tier = dense_tier or def_dense
    e_tier = expert_tier or def_expert
    for tname in (d_tier, e_tier):
        if tname not in SUPPORTED_TIERS:
            raise ValueError(f"Unsupported tier '{tname}'. Choose from {SUPPORTED_TIERS}")

    h_diag_map: Dict[str, Sequence[float]] = {}
    if hessian_diag_path is not None:
        h_diag_map = json.loads(Path(hessian_diag_path).read_text(encoding="utf-8"))
    used_hessian = False

    lib = conv.load_libsioq(lib_path)
    gpu_enc = None
    if use_gpu:
        try:
            probe = conv.SioqGpuEncoder()
            if probe.available:
                gpu_enc = probe
            else:
                probe.close()
        except Exception:
            gpu_enc = None

    sf_files = _iter_safetensors_files(input_path)
    parts_dir = (Path(work_dir) / "parts") if work_dir is not None else None
    if parts_dir is not None:
        parts_dir.mkdir(parents=True, exist_ok=True)

    out_path = Path(output_dir)
    writer = ctypes.c_void_p()
    if not stage_only:
        out_path.mkdir(parents=True, exist_ok=True)
        max_shard_bytes = int(shard_gib * (1024 ** 3))
        profile = SIOQ_PROFILE_P3_INT8_EXACT if (d_tier.startswith(("HI", "HSQ")) or e_tier.startswith(("HI", "HSQ"))) else SIOQ_PROFILE_L0_LOSSLESS
        rc = lib.sioq_writer_open(
            str(out_path).encode("utf-8"),
            ctypes.c_int(profile),
            ctypes.c_uint64(max_shard_bytes),
            ctypes.byref(writer),
        )
        if rc != 0:
            if gpu_enc is not None:
                gpu_enc.close()
            raise RuntimeError(f"sioq_writer_open failed: {rc}")

        rc = lib.sioq_writer_set_layout_abi(writer, ctypes.c_int(abi_enum), ctypes.c_uint32(0))
        if rc != 0:
            lib.sioq_writer_close(writer)
            if gpu_enc is not None:
                gpu_enc.close()
            raise RuntimeError(f"sioq_writer_set_layout_abi({abi}) failed: {rc}")

    source_hasher = hashlib.sha256()
    tensor_summaries: List[Dict[str, Any]] = []
    resumed_count = 0
    staged_count = 0

    try:
        for sf in sf_files:
            source_hasher.update(sf.name.encode("utf-8"))
            for name, dtype, shape, raw in _stream_safetensors_file(sf):
                source_hasher.update(name.encode("utf-8"))
                layer_key = _tensor_layer_key(name)
                if stage_only and only_layers is not None and layer_key not in only_layers:
                    continue
                tier_name = classify_tensor_tier(name, shape, d_tier, e_tier)

                cached = None
                if parts_dir is not None and (resume or not stage_only):
                    cached = _load_tensor_part_if_valid(parts_dir, conv, name, tier_name, shape, state_bits)

                if cached is not None:
                    desc, data_b, scale_b, aux_b = cached
                    resumed_count += 1
                else:
                    if len(shape) == 1:
                        rows, cols, num_exp = 1, int(shape[0]), 1
                    elif len(shape) == 2:
                        rows, cols, num_exp = int(shape[0]), int(shape[1]), 1
                    else:
                        num_exp = int(shape[0])
                        rows = 1
                        for d in shape[:-1]:
                            rows *= int(d)
                        cols = int(shape[-1])

                    desc = conv.SioqTensorDesc()
                    desc.name = name.encode("utf-8")[:127]
                    desc.act_mode = SIOQ_ACT_BF16
                    desc.rotation = SIOQ_ROT_NONE
                    desc.rows = rows
                    desc.cols = cols
                    desc.num_experts = num_exp
                    desc.split_k_groups = 1

                    data_b = b""
                    scale_b = b""
                    aux_b = b""

                    if tier_name == "BF16":
                        desc.tier = SIOQ_TIER_NATIVE_BF16
                        desc.scale_mode = SIOQ_SCALE_NONE
                        desc.rate_q4 = 64
                        if dtype == "BF16":
                            data_b = raw
                        elif dtype in ("F32", "F16"):
                            data_b = f32_list_to_bf16_bytes(_raw_to_f32_list(dtype, raw))
                        else:
                            data_b = raw
                    elif tier_name == "L0_BF16_TOP3":
                        bf16_raw = raw if dtype == "BF16" else f32_list_to_bf16_bytes(_raw_to_f32_list(dtype, raw))
                        data_b, scale_b = _pack_l0_bf16_top3_via_c(lib, bf16_raw)
                        desc.tier = SIOQ_TIER_L0_BF16_TOP3
                        desc.scale_mode = SIOQ_SCALE_L0_TOP3_EXP
                        desc.rate_q4 = 48
                    else:
                        vals = _raw_to_f32_list(dtype, raw)
                        is_expert = bool(_EXPERT_RE.search(name))
                        layer_id = layer_key if layer_key >= 0 else 0
                        # Shared per-layer MoE seed (zero extra FWHT across top-k active experts)
                        rot_seed = (SIOQ_V09_SEED_BASE ^ ((layer_id + 1) * 0x9E3779B97F4A7C15)) & ((1 << 64) - 1)
                        if not is_expert:
                            name_h = int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:8], "little")
                            rot_seed = (rot_seed ^ name_h) | 1

                        if tier_name in ("HI8", "HI6", "HI4_ROW_U4", "HI4_G128_U4"):
                            use_hwide = bool(_HWIDE_TENSOR_RE.search(name))
                            rot_mode = SIOQ_ROT_HWIDE if use_hwide else SIOQ_ROT_H128
                            data_b, scale_b = _pack_hi_via_c(lib, vals, rows, cols, tier_name, rot_mode, rot_seed)
                            desc.act_mode = SIOQ_ACT_I8_ROT
                            desc.rotation = rot_mode
                            desc.rot_seed_right = rot_seed
                            tflags = 0
                            if is_expert:
                                tflags |= SIOQ_TFLAG_SHARED_MOE_SEED
                            if tier_name == "HI8":
                                desc.tier = SIOQ_TIER_HI8
                                desc.scale_mode = SIOQ_SCALE_HI_ROW_F16
                                desc.rate_q4 = 32
                            elif tier_name == "HI6":
                                desc.tier = SIOQ_TIER_HI6
                                desc.scale_mode = SIOQ_SCALE_HI_ROW_F16
                                desc.rate_q4 = 24
                            else:
                                desc.tier = SIOQ_TIER_HI4
                                desc.scale_mode = SIOQ_SCALE_HI4_ROW_U4 if tier_name == "HI4_ROW_U4" else SIOQ_SCALE_HI4_G128_U4
                                desc.rate_q4 = 17
                                tflags |= SIOQ_TFLAG_MSE_CLIPPED
                            desc.reserved[0] = tflags
                        elif tier_name.startswith("POP25_"):
                            rate_q4 = POP25_RATE_Q4[tier_name]
                            seed_l = (rot_seed ^ 0xA5A5A5A5A5A5A5A5) | 1
                            h_diag = h_diag_map.get(name)
                            if h_diag is not None:
                                used_hessian = True
                            data_b, scale_b = _pack_pop25_via_c(
                                lib, conv, vals, rows, cols, rate_q4, seed_l, rot_seed,
                                state_bits=state_bits, gpu_enc=gpu_enc, h_diag=h_diag,
                            )
                            desc.tier = SIOQ_TIER_TRELLIS_I8
                            desc.act_mode = SIOQ_ACT_I8_ROT
                            desc.rotation = SIOQ_ROT_H128
                            desc.scale_mode = SIOQ_SCALE_TILE128_FP16
                            desc.codebook = SIOQ_CB_POP25
                            desc.rate_q4 = rate_q4
                            desc.state_bits = state_bits
                            desc.rot_seed_left = seed_l
                            desc.rot_seed_right = rot_seed
                            if is_expert:
                                desc.reserved[0] = SIOQ_TFLAG_SHARED_MOE_SEED
                        elif tier_name in ("HSQ4_UNIF_G8", "HSQ4_GAUSS_G16"):
                            use_hwide = bool(_HWIDE_TENSOR_RE.search(name))
                            rot_mode = SIOQ_ROT_HWIDE if use_hwide else SIOQ_ROT_H128
                            sm = SIOQ_SCALE_HSQ4_ROW_U2_G8 if tier_name == "HSQ4_UNIF_G8" else SIOQ_SCALE_HSQ4_ROW_U4_G16
                            data_b, scale_b = _pack_hsq4_via_c(lib, vals, rows, cols, sm, rot_mode, rot_seed)
                            desc.tier = SIOQ_TIER_HSQ4
                            desc.act_mode = SIOQ_ACT_I8_ROT
                            desc.rotation = rot_mode
                            desc.scale_mode = sm
                            desc.rate_q4 = 17
                            desc.rot_seed_right = rot_seed
                            tflags = SIOQ_TFLAG_MSE_CLIPPED | (SIOQ_TFLAG_SHARED_MOE_SEED if is_expert else 0)
                            desc.reserved[0] = tflags
                        elif tier_name in ("PRQ_I8", "PRQ_FP4"):
                            fp4_m = (tier_name == "PRQ_FP4")
                            rot_mode = SIOQ_ROT_H128 if (cols % 128 == 0) else SIOQ_ROT_NONE
                            data_b, scale_b = _pack_prq_via_c(lib, vals, rows, cols, fp4_m, rot_mode, rot_seed)
                            desc.tier = SIOQ_TIER_PRQ_FP4 if fp4_m else SIOQ_TIER_PRQ_I8
                            desc.act_mode = SIOQ_ACT_BF16 if fp4_m else SIOQ_ACT_I8_ROT
                            desc.rotation = rot_mode
                            desc.scale_mode = SIOQ_SCALE_HI_ROW_F16
                            desc.rate_q4 = 8
                            desc.rot_seed_right = rot_seed
                            if is_expert:
                                desc.reserved[0] = SIOQ_TFLAG_SHARED_MOE_SEED
                        elif tier_name in TRELLIS_V093_SPEC:
                            rate_q4, cb_id, norot_ctq = TRELLIS_V093_SPEC[tier_name]
                            seed_l = (rot_seed ^ 0xA5A5A5A5A5A5A5A5) | 1
                            h_diag = h_diag_map.get(name)
                            if h_diag is not None:
                                used_hessian = True
                            data_b, scale_b = _pack_trellis_v093_via_c(
                                lib, conv, vals, rows, cols, rate_q4, cb_id, norot_ctq,
                                seed_l, rot_seed, state_bits=state_bits, h_diag=h_diag,
                            )
                            desc.tier = SIOQ_TIER_TRELLIS_I8
                            desc.act_mode = SIOQ_ACT_I8_ROT if cb_id != SIOQ_CB_CPT_FP8 else SIOQ_ACT_BF16
                            desc.rotation = SIOQ_ROT_NONE if norot_ctq else SIOQ_ROT_H128
                            desc.scale_mode = SIOQ_SCALE_TILE128_FP16
                            desc.codebook = cb_id
                            desc.rate_q4 = rate_q4
                            desc.state_bits = state_bits
                            desc.rot_seed_left = 0 if norot_ctq else seed_l
                            desc.rot_seed_right = 0 if norot_ctq else rot_seed
                            tflags = (SIOQ_TFLAG_CURVETQ_NOROT if norot_ctq else 0) | (SIOQ_TFLAG_SHARED_MOE_SEED if is_expert else 0)
                            desc.reserved[0] = tflags
                        elif tier_name == "MXFP4":
                            data_b, scale_b = pack_mxfp4(vals, rows, cols)
                            desc.tier = SIOQ_TIER_MXFP4
                            desc.scale_mode = SIOQ_SCALE_UE8M0_RAW
                            desc.rate_q4 = 17
                        elif tier_name == "NVFP4":
                            h_diag = h_diag_map.get(name)
                            if optimize in ("quality", "both") or h_diag is not None:
                                if h_diag is not None:
                                    used_hessian = True
                                data_b, scale_b, aux_b = _pack_nvfp4_osfp4_via_c(
                                    lib, vals, rows, cols, h_diag=h_diag, use_osfp4_smooth=False
                                )
                            else:
                                data_b, scale_b, aux_b = pack_nvfp4(vals, rows, cols)
                            desc.tier = SIOQ_TIER_NVFP4
                            desc.scale_mode = SIOQ_SCALE_G16_E4M3_TENSOR
                            desc.rate_q4 = 18
                        elif tier_name == "E2M3":
                            data_b, scale_b = pack_fp6_e2m3(vals, rows, cols)
                            desc.tier = SIOQ_TIER_FP6_E2M3
                            desc.scale_mode = SIOQ_SCALE_UE8M0_RAW
                            desc.rate_q4 = 25
                        elif tier_name == "Q4_g64":
                            data_b, scale_b = pack_affine_q4_g64(vals, rows, cols)
                            desc.tier = SIOQ_TIER_AFFINE_Q4_G64
                            desc.scale_mode = SIOQ_SCALE_G64_AFFINE_SB16
                            desc.rate_q4 = 18
                        elif tier_name == "Q6_g64":
                            data_b, scale_b = pack_affine_q6_g64(vals, rows, cols)
                            desc.tier = SIOQ_TIER_AFFINE_Q6_G64
                            desc.scale_mode = SIOQ_SCALE_G64_AFFINE_SB16
                            desc.rate_q4 = 26
                        elif tier_name == "MXFP8":
                            data_b, scale_b = pack_mxfp8(vals, rows, cols)
                            desc.tier = SIOQ_TIER_FP8_E4M3
                            desc.scale_mode = SIOQ_SCALE_UE8M0_RAW
                            desc.rate_q4 = 33
                        else:
                            raise ValueError(f"Unhandled tier: {tier_name}")

                    if parts_dir is not None:
                        _save_tensor_part_atomic(
                            parts_dir, name, tier_name, shape, state_bits, desc, data_b, scale_b, aux_b
                        )
                        staged_count += 1

                if not stage_only:
                    d_ptr = ctypes.c_char_p(data_b) if data_b else None
                    s_ptr = ctypes.c_char_p(scale_b) if scale_b else None
                    a_ptr = ctypes.c_char_p(aux_b) if aux_b else None
                    rc = lib.sioq_writer_add_tensor(
                        writer,
                        ctypes.byref(desc),
                        d_ptr,
                        ctypes.c_size_t(len(data_b)),
                        s_ptr,
                        ctypes.c_size_t(len(scale_b)),
                        a_ptr,
                        ctypes.c_size_t(len(aux_b)),
                    )
                    if rc != 0:
                        raise RuntimeError(f"sioq_writer_add_tensor({name}) failed: {rc}")

                tensor_summaries.append({
                    "name": name,
                    "tier": tier_name,
                    "shape": shape,
                    "rotation": desc.rotation,
                    "data_bytes": len(data_b),
                    "scale_bytes": len(scale_b),
                    "aux_bytes": len(aux_b),
                })

        if not stage_only:
            src_sha = source_hasher.digest()
            hdr_flags = SIOQ_HDR_FLAG_CANONICAL if abi_enum == SIOQ_ABI_CANONICAL else 0
            lib.sioq_writer_set_flags(writer, ctypes.c_uint32(hdr_flags))
            lib.sioq_writer_set_source_sha256(writer, ctypes.c_char_p(src_sha))
            rc = lib.sioq_writer_finalize(writer)
            if rc != 0:
                raise RuntimeError(f"sioq_writer_finalize failed: {rc}")
    finally:
        if not stage_only:
            lib.sioq_writer_close(writer)
        if gpu_enc is not None:
            gpu_enc.close()

    if stage_only:
        return {
            "stage_only": True,
            "work_dir": str(work_dir),
            "only_layers": sorted(only_layers) if only_layers is not None else None,
            "staged_count": staged_count,
            "resumed_count": resumed_count,
            "tensor_count": len(tensor_summaries),
            "tensors": tensor_summaries,
        }

    # Compute authoritative library-computed canonical weights_sha256 and stamp shard headers in-place
    wt_sha_bytes = b"\x00" * 32
    shard_count = 0
    reader = ctypes.c_void_p()
    rc = lib.sioq_reader_open(str(out_path).encode("utf-8"), ctypes.byref(reader))
    if rc != 0:
        raise RuntimeError(f"sioq_reader_open post-pack failed: {rc}")
    try:
        sha_buf = (ctypes.c_uint8 * 32)()
        rc = lib.sioq_compute_weights_sha256(reader, sha_buf)
        if rc != 0:
            raise RuntimeError(f"sioq_compute_weights_sha256 failed: {rc}")
        wt_sha_bytes = bytes(sha_buf)
        shard_count = int(lib.sioq_reader_shard_count(reader))
    finally:
        lib.sioq_reader_close(reader)

    # Stamp weights_sha256 + SIOQ_HDR_FLAG_WEIGHTS_SHA256 (+ optional LAYER_MAJOR_HESSIAN) + recomputed header_crc32
    extra_hdr_flags = SIOQ_HDR_FLAG_WEIGHTS_SHA256 | ((1 << 9) if used_hessian else 0)
    for s_idx in range(shard_count):
        sp = out_path / f"model-{s_idx:05d}.sioq"
        with open(sp, "r+b") as fh:
            hdr = bytearray(fh.read(256))
            old_flags = struct.unpack_from("<I", hdr, 64)[0]
            struct.pack_into("<I", hdr, 64, old_flags | extra_hdr_flags)
            hdr[104:136] = wt_sha_bytes
            struct.pack_into("<I", hdr, 68, 0)
            crc = int(lib.sioq_crc32c(ctypes.c_char_p(bytes(hdr)), ctypes.c_size_t(256), ctypes.c_uint32(0)))
            struct.pack_into("<I", hdr, 68, crc)
            fh.seek(0)
            fh.write(hdr)

    result: Dict[str, Any] = {
        "abi": abi,
        "layout_abi": abi_enum,
        "payload_align_bytes": ABI_DEFAULT_ALIGN[abi_enum],
        "recipe": recipe or (f"optimize:{optimize}" if optimize else "abi-default"),
        "optimize": optimize,
        "dense_tier": d_tier,
        "expert_tier": e_tier,
        "tensor_count": len(tensor_summaries),
        "tensors": tensor_summaries,
        "weights_sha256": wt_sha_bytes.hex(),
        "verified": False,
        "shard_count": shard_count,
        "resumed_count": resumed_count,
        "staged_count": staged_count,
    }

    if verify:
        reader = ctypes.c_void_p()
        rc = lib.sioq_reader_open(str(out_path).encode("utf-8"), ctypes.byref(reader))
        if rc != 0:
            raise RuntimeError(f"sioq_reader_open verification failed: {rc}")
        try:
            rc = lib.sioq_reader_verify_all(reader)
            if rc != 0:
                raise RuntimeError(f"sioq_reader_verify_all CRC32C failed: {rc}")
            got_abi = int(lib.sioq_reader_layout_abi(reader))
            got_align = int(lib.sioq_reader_payload_align(reader))
            if got_abi != abi_enum or got_align != ABI_DEFAULT_ALIGN[abi_enum]:
                raise RuntimeError(
                    f"ABI/align verification mismatch: got ({got_abi}, {got_align}) "
                    f"want ({abi_enum}, {ABI_DEFAULT_ALIGN[abi_enum]})"
                )
            hdr_sha = (ctypes.c_uint8 * 32)()
            if not lib.sioq_reader_weights_sha256(reader, hdr_sha) or bytes(hdr_sha) != wt_sha_bytes:
                raise RuntimeError("Stamped weights_sha256 verification failed")
            result["verified"] = True
            result["shard_count"] = int(lib.sioq_reader_shard_count(reader))
            result["verified_tensor_count"] = int(lib.sioq_reader_tensor_count(reader))
        finally:
            lib.sioq_reader_close(reader)

    if not quiet:
        print(
            f"[SiOQ v0.9.0] Packed {len(tensor_summaries)} tensors -> {out_path} "
            f"(abi={abi} [{abi_enum}], align={result['payload_align_bytes']} B, "
            f"dense={d_tier}, expert={e_tier}, weights_sha256={wt_sha_bytes.hex()[:16]}..., "
            f"verified={result['verified']})"
        )
    if heal_scales_out is not None:
        import sioq_heal_scales as hs
        heal_res = hs.heal_sioq_scales(
            base_dir=out_path,
            ref_safetensors=input_path,
            out_overlay_path=heal_scales_out,
            h_diag_by_tensor=h_diag_map if h_diag_map else None,
            lib_path=lib_path,
            quiet=quiet,
        )
        result["scale_overlay"] = heal_res

    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="SiOQ v0.9.0 Streaming Multi-ABI & Canonical Safetensors -> .sioq Model Packer"
    )
    parser.add_argument("--input", required=True, help="Input .safetensors file or checkpoint directory")
    parser.add_argument("--output", required=True, help="Output directory for page-aligned .sioq shards")
    parser.add_argument(
        "--abi",
        choices=sorted(ABI_NAME_TO_ENUM.keys()),
        default="canonical",
        help="Target silicon layout_abi (default: canonical)",
    )
    parser.add_argument(
        "--recipe",
        choices=sorted(RECIPE_DEFAULTS.keys()),
        default=None,
        help="Unified v0.9 canonical recipe (hi-i8 or mxfp)",
    )
    parser.add_argument(
        "--optimize",
        choices=("both", "speed", "quality", "balanced"),
        default=None,
        help="v0.9.3 packing optimization goal: speed, quality, or both (Pareto best)",
    )
    parser.add_argument(
        "--target-bpw",
        type=float,
        default=None,
        help="Optional target bits/weight for --optimize (e.g., 16, 8, 6, 4, 3, 2.5, 2, 1.5)",
    )
    parser.add_argument(
        "--dense-tier",
        choices=list(SUPPORTED_TIERS),
        default=None,
        help="Override dense/trunk/lm_head tier (defaults to recipe/ABI)",
    )
    parser.add_argument(
        "--expert-tier",
        choices=list(SUPPORTED_TIERS),
        default=None,
        help="Override routed MoE expert tier (defaults to recipe/ABI)",
    )
    parser.add_argument(
        "--shard-gib",
        type=float,
        default=16.0,
        help="Maximum shard size in GiB (default: 16.0)",
    )
    parser.add_argument(
        "--no-verify",
        dest="verify",
        action="store_false",
        help="Skip post-pack CRC32C verification via libsioq",
    )
    parser.add_argument(
        "--lib",
        default=None,
        help="Optional path to libsioq shared library (defaults to build/libsioq.{dylib,so})",
    )
    parser.add_argument("--work-dir", default=None, help="Directory for atomic per-tensor resumable .part cache")
    parser.add_argument("--resume", action="store_true", help="Reuse verified .part files from --work-dir")
    parser.add_argument("--stage-only", action="store_true", help="Only stage .part files into --work-dir without assembling shards")
    parser.add_argument("--only-layers", default=None, help="Comma-separated layer IDs/ranges (e.g. '-1,0-7') for --stage-only workers")
    parser.add_argument("--state-bits", type=int, choices=(12, 16), default=12, help="POP25 trellis state bits (12 or 16)")
    parser.add_argument("--gpu", action="store_true", help="Use Metal/CUDA GPU 12b/16b Viterbi + LS refit encoder when available")
    parser.add_argument("--hessian-diag", default=None, help="Optional JSON mapping tensor names to per-input-channel diagonal Hessian E[x_j^2]")
    parser.add_argument("--heal-scales", default=None, help="Optional output path for post-pack .sioq-scales (SIOQSC01) calibration overlay")
    parser.add_argument("--quiet", action="store_true", help="Suppress progress summary")
    args = parser.parse_args(argv)

    tools_dir = str(Path(__file__).resolve().parent)
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)

    pack_safetensors_model_to_sioq(
        input_path=args.input,
        output_dir=args.output,
        abi=args.abi,
        recipe=args.recipe,
        dense_tier=args.dense_tier,
        expert_tier=args.expert_tier,
        shard_gib=args.shard_gib,
        verify=args.verify,
        lib_path=args.lib,
        quiet=args.quiet,
        work_dir=args.work_dir,
        resume=args.resume,
        stage_only=args.stage_only,
        only_layers=parse_only_layers(args.only_layers),
        state_bits=args.state_bits,
        use_gpu=args.gpu,
        hessian_diag_path=args.hessian_diag,
        heal_scales_out=args.heal_scales,
        optimize=args.optimize,
        target_bpw=args.target_bpw,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
