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
import fnmatch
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
SIOQ_ABI_NV_SM89 = 13
SIOQ_ABI_CANONICAL = 16

ABI_NAME_TO_ENUM: Dict[str, int] = {
    "canonical": SIOQ_ABI_CANONICAL,
    "nax": SIOQ_ABI_APPLE_NAX,
    "msimd": SIOQ_ABI_APPLE_MSIMD,
    "sm12x": SIOQ_ABI_NV_SM12X,
    "gfx115x": SIOQ_ABI_AMD_GFX115X,
    "sm8x": SIOQ_ABI_NV_SM8X,
    "sm89": SIOQ_ABI_NV_SM89,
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
    SIOQ_ABI_NV_SM89: 4096,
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
SIOQ_TIER_FP6_E3M2 = 11
SIOQ_TIER_AFFINE_Q8_G64 = 15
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
SIOQ_ACT_I8_BLK128 = 3

SIOQ_ROT_NONE = 0
SIOQ_ROT_H128 = 1
SIOQ_ROT_HWIDE = 2

SIOQ_SCALE_NONE = 0
SIOQ_SCALE_TILE128_FP16 = 1
SIOQ_SCALE_UE8M0_RAW = 2
SIOQ_SCALE_L0_TOP3_EXP = 4
SIOQ_SCALE_G32_FP16_A8 = 7
SIOQ_SCALE_HSQ4_ROW_U4_G16 = 8
SIOQ_SCALE_G16_E4M3_TENSOR = 9
SIOQ_SCALE_G64_AFFINE_SB16 = 10
SIOQ_SCALE_HI_ROW_F16 = 11
SIOQ_SCALE_HI_G128_F16 = 12
SIOQ_SCALE_HI4_G128_U4 = 13
SIOQ_SCALE_HSQ4_ROW_U2_G8 = 14
SIOQ_SCALE_HI4_ROW_U4 = 15
SIOQ_SCALE_TRELLIS_G128_F16 = 16
SIOQ_SCALE_TRELLIS_ROW_U4_G128 = 17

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
    # tier_name: (rate_q4, codebook, default_norot_curvetq)
    "CPT_I8_150":  (6,  SIOQ_CB_CPT_I8,  False),
    "CPT_I8_200":  (8,  SIOQ_CB_CPT_I8,  False),
    "CPT_I8_250":  (10, SIOQ_CB_CPT_I8,  False),
    "CPT_I8_300":  (12, SIOQ_CB_CPT_I8,  False),
    "CPT_FP8_150": (6,  SIOQ_CB_CPT_FP8, False),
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
    "CPT_FP8_150", "CPT_FP8_200", "CPT_FP8_250", "CPT_FP8_300",
    "CURVETQ_200", "CURVETQ_250", "CURVETQ_300",
    "INT8_G32",
    "MXFP4", "NVFP4", "E2M3", "E3M2", "Q8_g64", "Q6_g64", "Q4_g64", "MXFP8", "BF16", "L0_BF16_TOP3",
)

OPTIMIZE_MODES = ("both", "speed", "quality")
CPT_ROTATION_MODES = ("auto", "none", "h128")
ACT_MODES = ("auto", "i8-rot", "i8-blk128")
TRELLIS_SCALE_MODES = ("tile128", "row-u4-g128", "g128-f16")


def select_packing_tiers(
    optimize: str,
    abi: str = "canonical",
    target_bpw: Optional[float] = None,
) -> Tuple[str, str]:
    """Select hardware-exact (dense_tier, expert_tier) for SiOQ v0.9.4 optimization goal:
      - optimize == 'speed'   : maximum tok/s & minimal compute overhead
      - optimize == 'quality' : maximum KL/SQNR fidelity per bit budget
      - optimize == 'both'    : Pareto-optimal Speed + Quality (default v0.9.4)
    Matches `sioq_select_packing_name()` in `src/core/sioq_v093_codecs.c` 1:1 across all ABIs.
    """
    opt = optimize.lower()
    if opt == "balanced":
        opt = "both"
    if opt not in OPTIMIZE_MODES:
        raise ValueError(f"Unsupported optimize mode '{optimize}'; choose from {OPTIMIZE_MODES}")

    has_nv_fp4 = abi in ("sm12x", "sm100")
    has_mxfp4 = abi == "cdna4"
    has_fp4_tc = has_nv_fp4 or has_mxfp4
    has_fp8_tc = has_fp4_tc or abi in ("sm90", "sm89", "cdna3", "rdna4")
    is_volta = abi == "sm70"
    is_msimd = abi == "msimd"

    if target_bpw is not None:
        b = float(target_bpw)
        if b >= 10.0:
            t = "BF16" if opt == "speed" else "L0_BF16_TOP3"
            return (t, t)
        if b >= 7.5:
            if has_fp8_tc:
                return ("MXFP8", "MXFP8")
            if is_volta or is_msimd:
                return ("Q8_g64", "Q8_g64")
            return ("HI8", "HI8")
        if b >= 5.5:
            if has_fp4_tc:
                return ("E2M3", "E2M3")
            if is_volta or is_msimd:
                return ("Q6_g64", "Q6_g64")
            t = "Q6_g64" if opt == "quality" else "HI6"
            if has_fp8_tc:
                return ("MXFP8" if opt == "quality" else t, t)
            return ("HI8" if opt == "quality" else t, t)
        if b >= 3.75:
            if has_nv_fp4:
                return ("E2M3", "NVFP4")
            if has_mxfp4:
                return ("E2M3", "MXFP4")
            if is_volta or is_msimd:
                return ("Q6_g64", "Q4_g64")
            e_t = "HSQ4_GAUSS_G16" if opt == "quality" else "HSQ4_UNIF_G8"
            if has_fp8_tc:
                d_t = "HSQ4_UNIF_G8" if opt == "speed" else "MXFP8"
                return (d_t, e_t)
            d_t = "HI8" if opt == "quality" else ("HI6" if opt == "both" else "HSQ4_UNIF_G8")
            return (d_t, e_t)
        if b >= 2.75:
            d_t = (
                "E2M3" if has_fp4_tc
                else ("MXFP8" if has_fp8_tc else ("Q6_g64" if (is_msimd or is_volta) else ("HI8" if opt == "quality" else "HI6")))
            )
            if opt == "speed":
                return (d_t, "POP25_300")
            return (d_t, "CPT_FP8_300" if has_fp8_tc else "CPT_I8_300")
        if b >= 2.25:
            d_t = (
                "E2M3" if has_fp4_tc
                else ("MXFP8" if has_fp8_tc else ("Q6_g64" if (is_msimd or is_volta) else "HI6"))
            )
            if opt == "speed":
                return (d_t, "POP25_250")
            return (d_t, "CPT_FP8_250" if has_fp8_tc else "CPT_I8_250")
        # 1.5 - 2.0 bpw
        d_t = (
            "E2M3" if has_fp4_tc
            else ("MXFP8" if has_fp8_tc else ("Q6_g64" if (is_msimd or is_volta) else "HI6"))
        )
        if opt == "speed":
            return (d_t, "PRQ_FP4" if has_fp4_tc else "PRQ_I8")
        if b <= 1.65:
            return (d_t, "CPT_FP8_150" if has_fp8_tc else "CPT_I8_150")
        return (d_t, "CPT_FP8_200" if has_fp8_tc else "CPT_I8_200")

    # Default mixed-precision (dense, expert) pair when target_bpw is not explicitly pinned
    if has_nv_fp4:
        return ("E2M3", "NVFP4")
    if has_mxfp4:
        return ("E2M3", "MXFP4")
    if is_volta or is_msimd:
        return ("Q6_g64", "Q4_g64")
    if has_fp8_tc:
        return ("MXFP8", "HSQ4_GAUSS_G16" if opt == "quality" else "HSQ4_UNIF_G8")
    if opt == "speed":
        return ("HI6", "HSQ4_UNIF_G8")
    if opt == "quality":
        return ("HI8", "HSQ4_GAUSS_G16")
    return ("HI8", "HSQ4_UNIF_G8")

RECIPE_DEFAULTS: Dict[str, Tuple[str, str]] = {
    "hi-i8": ("HI8", "HSQ4_UNIF_G8"),
    "mxfp": ("E2M3", "MXFP4"),
}

DEFAULT_ABI_RECIPE: Dict[str, Tuple[str, str]] = {
    # (dense_trunk_and_lm_head_tier, routed_expert_tier) — v0.9.4 hardware-exact presets
    "canonical": ("HI8", "HSQ4_UNIF_G8"),
    "sm12x": ("E2M3", "NVFP4"),
    "sm100": ("E2M3", "NVFP4"),
    "cdna4": ("E2M3", "MXFP4"),
    "gfx115x": ("HI6", "HSQ4_UNIF_G8"),
    "rdna4": ("MXFP8", "HSQ4_UNIF_G8"),
    "cdna3": ("MXFP8", "HSQ4_UNIF_G8"),
    "xe2": ("HI8", "HSQ4_UNIF_G8"),
    "sm8x": ("HI8", "HSQ4_UNIF_G8"),
    "sm89": ("MXFP8", "HSQ4_UNIF_G8"),
    "sm90": ("MXFP8", "HSQ4_UNIF_G8"),
    "sm70": ("Q6_g64", "Q4_g64"),
    "nax": ("HI8", "HSQ4_UNIF_G8"),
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

    # v0.9.6: Pack global 4B float32 tensor_scale into leading 4B of `scales` (aux_bytes = 0)
    scales_with_hdr = struct.pack("<f", tensor_scale) + bytes(scales)
    return bytes(codes), scales_with_hdr, b""


def dequant_nvfp4(codes: bytes, scales: bytes, aux: bytes, rows: int, cols: int) -> List[float]:
    n_blk = cols // 16
    raw_len = rows * n_blk
    if len(aux) >= 4:
        tensor_scale = struct.unpack("<f", aux[:4])[0]
        sc_bytes = scales
    elif len(scales) == raw_len + 4:
        tensor_scale = struct.unpack("<f", scales[:4])[0]
        sc_bytes = scales[4:]
    else:
        tensor_scale = 1.0
        sc_bytes = scales
    out = [0.0] * (rows * cols)
    for r in range(rows):
        for b in range(n_blk):
            sc = _E4M3_TABLE[sc_bytes[r * n_blk + b]] * tensor_scale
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
        n_sc = rows * (cols // 128)
        codes_buf = (ctypes.c_uint8 * code_bytes)()
        sc_buf = (ctypes.c_uint16 * n_sc)()
        rc = lib.sioq_hi6_encode(
            f_arr, rows, cols, SIOQ_SCALE_HI_G128_F16, rot_mode, rot_seed, codes_buf, sc_buf
        )
        if rc != 0:
            raise RuntimeError(f"sioq_hi6_encode failed: {rc}")
        return ctypes.string_at(codes_buf, code_bytes), ctypes.string_at(sc_buf, n_sc * 2)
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


def _pack_hsq4_hessian_via_c(
    lib: ctypes.CDLL,
    vals: Sequence[float],
    h_in_f64: Any,
    rows: int,
    cols: int,
    scale_mode: int,
    rot_mode: int,
    rot_seed: int,
    damp_ratio: float = 0.01,
) -> Tuple[bytes, bytes]:
    """v0.9.5: Full-matrix H_in LDLQ encoder for HSQ4 (wire-compatible SIOQ_TIER_HSQ4)."""
    n_el = rows * cols
    _owner, f_ptr = _as_f32_cptr(vals, n_el)
    if _np is not None:
        h_arr = _np.ascontiguousarray(h_in_f64, dtype=_np.float64).reshape(cols, cols)
        h_ptr = ctypes.cast(h_arr.ctypes.data, ctypes.POINTER(ctypes.c_double))
    else:
        h_arr = (ctypes.c_double * (cols * cols))(*h_in_f64)
        h_ptr = h_arr
    c_len = rows * (cols // 2)
    s_len = rows * 2 + rows * (cols // 32)
    codes = (ctypes.c_uint8 * c_len)()
    scales = (ctypes.c_uint8 * s_len)()
    fn = lib.sioq_hsq4_hessian_encode_packed
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double),
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_float,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
    ]
    fn.restype = ctypes.c_int
    rc = fn(f_ptr, h_ptr, rows, cols, scale_mode, rot_mode, rot_seed, float(damp_ratio), codes, scales)
    if rc != 0:
        raise RuntimeError(f"sioq_hsq4_hessian_encode_packed(mode={scale_mode}) failed: {rc}")
    return ctypes.string_at(codes, c_len), ctypes.string_at(scales, s_len)


def _pack_trellis_g128_via_c(
    lib: ctypes.CDLL,
    conv_mod: Any,
    vals: Sequence[float],
    rows: int,
    cols: int,
    rate_q4: int,
    codebook: int,
    scale_mode: int,
    rot_mode: int,
    seed_l: int,
    seed_r: int,
    state_bits: int = 12,
    h_diag: Optional[Sequence[float]] = None,
) -> Tuple[bytes, bytes]:
    """v0.9.5: Per-K=128 block-scaled trellis encoder (G128_F16 or ROW_U4_G128)."""
    n_el = rows * cols
    _owner, f_ptr = _as_f32_cptr(vals, n_el)
    hd_arr = (ctypes.c_float * cols)(*[float(x) for x in h_diag]) if (h_diag is not None and len(h_diag) == cols) else None
    grp_bytes = int(lib.sioq_ring128_group_bytes(rate_q4))
    out_bytes = (rows // 32) * (cols // 128) * grp_bytes
    sc_fn = lib.sioq_trellis_g128_scale_bytes
    sc_fn.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int]
    sc_fn.restype = ctypes.c_size_t
    sc_bytes = int(sc_fn(rows, cols, scale_mode))
    striped = (ctypes.c_uint8 * out_bytes)()
    scales = (ctypes.c_uint8 * sc_bytes)()
    cfg = conv_mod.SioqTrellisCfg(
        rate_q4=rate_q4,
        state_bits=state_bits,
        codebook=codebook,
        open_chain=False,
        max_closures=3,
        scale_override=0.0,
    )
    stats = conv_mod.SioqTrellisStats()
    fn = lib.sioq_trellis_encode_matrix_g128
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(conv_mod.SioqTrellisCfg), ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(conv_mod.SioqTrellisStats),
    ]
    fn.restype = ctypes.c_int
    rc = fn(f_ptr, hd_arr, rows, cols, ctypes.byref(cfg), scale_mode, rot_mode, seed_l, seed_r, striped, scales, ctypes.byref(stats))
    if rc != 0:
        raise RuntimeError(f"sioq_trellis_encode_matrix_g128(sm={scale_mode}) failed: {rc}")
    return ctypes.string_at(striped, out_bytes), ctypes.string_at(scales, sc_bytes)


class _SioqHessianCfg(ctypes.Structure):
    _fields_ = [
        ("damp_ratio", ctypes.c_float),
        ("use_block_ldl", ctypes.c_bool),
        ("num_passes", ctypes.c_uint32),
        ("scale_mode", ctypes.c_int),
        ("no_rotation", ctypes.c_bool),
        ("diag_h_out", ctypes.POINTER(ctypes.c_double)),
        ("use_rot_blocks", ctypes.c_bool),
        ("rot_in_log2", ctypes.c_uint8),
        ("rot_out_log2", ctypes.c_uint8),
        ("row_contig_ring", ctypes.c_bool),
    ]


class _SioqHessianStats(ctypes.Structure):
    _fields_ = [
        ("unweighted_snr_db", ctypes.c_double),
        ("hessian_weighted_snr_db", ctypes.c_double),
        ("proxy_mse_ratio", ctypes.c_double),
    ]


def _pack_trellis_hessian_2sided_via_c(
    lib: ctypes.CDLL,
    conv_mod: Any,
    vals: Sequence[float],
    h_in_f64: Any,
    h_out_f64: Optional[Any],
    rows: int,
    cols: int,
    rate_q4: int,
    codebook: int,
    seed_l: int,
    seed_r: int,
    state_bits: int = 12,
    damp_ratio: float = 0.01,
    num_passes: int = 2,
    scale_mode: int = SIOQ_SCALE_TILE128_FP16,
    no_rotation: bool = False,
    diag_h_out_f64: Optional[Any] = None,
    return_stats: bool = False,
) -> Any:
    """v0.9.6+ W1: N-pass monotone two-sided H_in/H_out LDLQ trellis encoder with ROW_U4_G128/G128_F16/ROT_NONE + diag_h_out."""
    n_el = rows * cols
    _owner, f_ptr = _as_f32_cptr(vals, n_el)
    if _np is not None:
        hin_arr = _np.ascontiguousarray(h_in_f64, dtype=_np.float64).reshape(cols, cols)
        hin_ptr = ctypes.cast(hin_arr.ctypes.data, ctypes.POINTER(ctypes.c_double))
        if h_out_f64 is not None:
            hout_arr = _np.ascontiguousarray(h_out_f64, dtype=_np.float64).reshape(rows, rows)
            hout_ptr = ctypes.cast(hout_arr.ctypes.data, ctypes.POINTER(ctypes.c_double))
        else:
            hout_arr = None
            hout_ptr = None
        if diag_h_out_f64 is not None and hout_ptr is None:
            dhout_arr = _np.ascontiguousarray(diag_h_out_f64, dtype=_np.float64).reshape(rows)
            dhout_ptr = ctypes.cast(dhout_arr.ctypes.data, ctypes.POINTER(ctypes.c_double))
        else:
            dhout_arr = None
            dhout_ptr = None
    else:
        hin_arr = (ctypes.c_double * (cols * cols))(*h_in_f64)
        hin_ptr = hin_arr
        if h_out_f64 is not None:
            hout_arr = (ctypes.c_double * (rows * rows))(*h_out_f64)
            hout_ptr = hout_arr
        else:
            hout_arr = None
            hout_ptr = None
        if diag_h_out_f64 is not None and hout_ptr is None:
            dhout_arr = (ctypes.c_double * rows)(*diag_h_out_f64)
            dhout_ptr = dhout_arr
        else:
            dhout_arr = None
            dhout_ptr = None
    grp_bytes = int(lib.sioq_ring128_group_bytes(rate_q4))
    out_bytes = (rows // 32) * (cols // 128) * grp_bytes
    if scale_mode in (SIOQ_SCALE_TRELLIS_ROW_U4_G128, SIOQ_SCALE_TRELLIS_G128_F16):
        lib.sioq_trellis_g128_scale_bytes.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int]
        lib.sioq_trellis_g128_scale_bytes.restype = ctypes.c_size_t
        sc_bytes = int(lib.sioq_trellis_g128_scale_bytes(rows, cols, int(scale_mode)))
    else:
        sc_bytes = (rows // 128) * (cols // 128) * 2
    striped = (ctypes.c_uint8 * out_bytes)()
    scales = (ctypes.c_uint8 * sc_bytes)()
    tcfg = conv_mod.SioqTrellisCfg(
        rate_q4=rate_q4, state_bits=state_bits, codebook=codebook,
        open_chain=False, max_closures=3, scale_override=0.0,
    )
    hcfg = _SioqHessianCfg(
        damp_ratio=float(damp_ratio),
        use_block_ldl=True,
        num_passes=max(1, int(num_passes)),
        scale_mode=int(scale_mode),
        no_rotation=bool(no_rotation),
        diag_h_out=dhout_ptr,
    )
    hstats = _SioqHessianStats()
    fn = lib.sioq_hessian_quantize_matrix_ex
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(conv_mod.SioqTrellisCfg), ctypes.POINTER(_SioqHessianCfg),
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(_SioqHessianStats),
    ]
    fn.restype = ctypes.c_int
    rc = fn(f_ptr, hin_ptr, hout_ptr, rows, cols, ctypes.byref(tcfg), ctypes.byref(hcfg), seed_l, seed_r, striped, scales, None, ctypes.byref(hstats))
    if rc != 0:
        raise RuntimeError(f"sioq_hessian_quantize_matrix_ex(sm={scale_mode},passes={num_passes}) failed: {rc}")
    res = (ctypes.string_at(striped, out_bytes), ctypes.string_at(scales, sc_bytes))
    if return_stats:
        return res[0], res[1], {
            "unweighted_snr_db": float(hstats.unweighted_snr_db),
            "hessian_weighted_snr_db": float(hstats.hessian_weighted_snr_db),
            "proxy_mse_ratio": float(hstats.proxy_mse_ratio),
        }
    return res


class _HessianArchive:
    """Lazy wrapper over a single .npz file or a directory of layer-sharded .npz Hessian files."""

    def __init__(self, path: Union[str, Path]) -> None:
        p = Path(path)
        self._single = None
        self._dir_files: List[Path] = []
        self._cache: Dict[Path, Any] = {}
        self._key_map: Dict[str, Path] = {}
        if p.is_file():
            self._single = _np.load(str(p), allow_pickle=False)
        elif p.is_dir():
            self._dir_files = sorted(p.glob("*.npz"))
            for fp in self._dir_files:
                with _np.load(str(fp), allow_pickle=False) as z:
                    for k in z.files:
                        self._key_map[k] = fp
        else:
            raise FileNotFoundError(f"Hessian path not found: {p}")

    def __contains__(self, key: str) -> bool:
        if self._single is not None:
            return key in self._single
        return key in self._key_map

    def __getitem__(self, key: str) -> Any:
        if self._single is not None:
            return self._single[key]
        fp = self._key_map[key]
        if fp not in self._cache:
            # Keep at most 2 layer shards resident in RAM during layer-major streaming
            if len(self._cache) >= 2:
                old_k = next(iter(self._cache))
                try:
                    self._cache[old_k].close()
                except Exception:
                    pass
                del self._cache[old_k]
            self._cache[fp] = _np.load(str(fp), allow_pickle=False)
        return self._cache[fp][key]

    def close(self) -> None:
        if self._single is not None:
            self._single.close()
        for z in self._cache.values():
            try:
                z.close()
            except Exception:
                pass
        self._cache.clear()


def _resolve_h_out_for_tensor(
    h_full_npz: Optional[Any], name: str, rows: int
) -> Tuple[Optional[Any], Optional[Any]]:
    """W1 hierarchical output-space Fisher lookup (returns (dense_H_out, diag_H_out)).

    Priority:
      1. Exact tensor key `{name}.H_out_fisher` (or legacy `{name}.H_out`)
      2. Shared layer residual key `layer.{L}.residual_out.H_out_fisher` (for `down_proj` tensors)
      3. Exact diagonal key `{name}.H_out_fisher_diag`
      4. (None, None) -> input-only LDLQ fallback
    """
    if h_full_npz is None:
        return None, None
    for k in (f"{name}.H_out_fisher", f"{name}.H_out"):
        if k in h_full_npz:
            arr = h_full_npz[k]
            if arr.ndim == 2 and arr.shape == (rows, rows):
                return arr, None
            if arr.ndim == 1 and arr.shape == (rows,):
                return None, arr
    if "down_proj" in name.lower():
        m = _LAYER_IDX_RE.search(name)
        if m:
            rk = f"layer.{int(m.group(1))}.residual_out.H_out_fisher"
            if rk in h_full_npz:
                arr = h_full_npz[rk]
                if arr.ndim == 2 and arr.shape == (rows, rows):
                    return arr, None
    dk = f"{name}.H_out_fisher_diag"
    if dk in h_full_npz:
        arr = h_full_npz[dk]
        if arr.ndim == 1 and arr.shape == (rows,):
            return None, arr
    return None, None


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
    # v0.9.6: Pack 4B f32 tensor_scale into leading 4B of `scales` (aux_bytes = 0)
    scales_with_hdr = struct.pack("<f", float(t_scale.value)) + ctypes.string_at(scales, s_len)
    return ctypes.string_at(codes, c_len), scales_with_hdr, b""


def _pack_fp6_e3m2_via_c(
    lib: ctypes.CDLL,
    vals: Sequence[float],
    rows: int,
    cols: int,
) -> Tuple[bytes, bytes]:
    n_el = rows * cols
    _owner, f_ptr = _as_f32_cptr(vals, n_el)
    c_len = rows * (cols // 4) * 3
    s_len = rows * (cols // 32)
    codes = (ctypes.c_uint8 * c_len)()
    scales = (ctypes.c_uint8 * s_len)()
    fn = lib.sioq_fp6_e3m2_encode
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
    ]
    fn.restype = ctypes.c_int
    rc = fn(f_ptr, rows, cols, codes, scales)
    if rc != 0:
        raise RuntimeError(f"sioq_fp6_e3m2_encode failed: {rc}")
    return ctypes.string_at(codes, c_len), ctypes.string_at(scales, s_len)


def _pack_affine_q8_g64_via_c(
    lib: ctypes.CDLL,
    vals: Sequence[float],
    rows: int,
    cols: int,
) -> Tuple[bytes, bytes]:
    n_el = rows * cols
    _owner, f_ptr = _as_f32_cptr(vals, n_el)
    c_len = rows * cols
    s_len = rows * (cols // 64) * 4
    codes = (ctypes.c_uint8 * c_len)()
    scales = (ctypes.c_uint32 * (rows * (cols // 64)))()
    fn = lib.sioq_affine_q8_g64_encode
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint32),
    ]
    fn.restype = ctypes.c_int
    rc = fn(f_ptr, rows, cols, codes, scales)
    if rc != 0:
        raise RuntimeError(f"sioq_affine_q8_g64_encode failed: {rc}")
    return ctypes.string_at(codes, c_len), ctypes.string_at(scales, s_len)


def _cpt_auto_rotation_via_c(
    lib: ctypes.CDLL,
    vals: Sequence[float],
    rows: int,
    cols: int,
    kurtosis_thr: float = 0.0,
    row_ratio_thr: float = 0.0,
) -> Tuple[int, float, float]:
    n_el = rows * cols
    _owner, f_ptr = _as_f32_cptr(vals, n_el)
    out_kurt = ctypes.c_float(0.0)
    out_ratio = ctypes.c_float(1.0)
    fn = lib.sioq_cpt_auto_rotation
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_float, ctypes.c_float,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ]
    fn.restype = ctypes.c_int
    rot = int(fn(f_ptr, rows, cols, kurtosis_thr, row_ratio_thr, ctypes.byref(out_kurt), ctypes.byref(out_ratio)))
    return rot, float(out_kurt.value), float(out_ratio.value)


# =============================================================================
# P5 Offline Packer Codecs: INT8-g32 Dense Trunk, Lossless C12 BF16,
# 8-Candidate Scale Search (1.0-1.5x), and FP64 imatrix-ALS
# =============================================================================

SIOQ_BF16_C12_MAGIC = 0x32314353  # "SC12" LE


def pack_int8_g32(
    vals: Sequence[float],
    rows: int,
    cols: int,
    imatrix_diag: Optional[Sequence[float]] = None,
    scale_search_cands: int = 1,
    als_iters: int = 0,
    lib: Optional[ctypes.CDLL] = None,
) -> Tuple[bytes, bytes]:
    """Pack [rows, cols] (cols % 32 == 0) into symmetric group-32 INT8 (8.50 bpw):
    data = signed int8 [-127..+127], scales = per-32 IEEE-754 FP16 (amax/127.0, zero 7/8 bias).
    Wire-compatible with SIOQ_TIER_HI8 (17) + SIOQ_SCALE_G32_FP16_A8 (7) + SIOQ_ROT_NONE (0).
    """
    if cols % 32 != 0:
        raise ValueError(f"INT8_G32 requires cols % 32 == 0, got {cols}")
    n_el = rows * cols
    n_grp = cols // 32
    if lib is not None and hasattr(lib, "sioq_int8_g32_encode"):
        _owner, f_ptr = _as_f32_cptr(vals, n_el)
        if imatrix_diag is not None and len(imatrix_diag) == cols:
            d_arr = (ctypes.c_double * cols)(*[float(x) for x in imatrix_diag])
            d_ptr = d_arr
        else:
            d_arr = None
            d_ptr = None
        codes = (ctypes.c_int8 * n_el)()
        scales = (ctypes.c_uint16 * (rows * n_grp))()
        fn = lib.sioq_int8_g32_encode
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double),
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_uint16),
        ]
        fn.restype = ctypes.c_int
        rc = fn(f_ptr, d_ptr, rows, cols, int(scale_search_cands), int(als_iters), codes, scales)
        if rc != 0:
            raise RuntimeError(f"sioq_int8_g32_encode failed: {rc}")
        return ctypes.string_at(codes, n_el), ctypes.string_at(scales, rows * n_grp * 2)

    # Pure-Python stdlib fallback (bit-exact with C implementation)
    codes_b = bytearray(n_el)
    scales_b = bytearray(rows * n_grp * 2)
    n_cands = max(1, min(16, int(scale_search_cands)))
    n_als = max(0, min(16, int(als_iters)))
    for r in range(rows):
        row_base = r * cols
        for g in range(n_grp):
            k0 = row_base + g * 32
            wg = vals[k0 : k0 + 32]
            dg = imatrix_diag[g * 32 : g * 32 + 32] if (imatrix_diag is not None and len(imatrix_diag) == cols) else None
            amax = max((abs(float(v)) for v in wg), default=0.0)
            if amax <= 0.0:
                struct.pack_into("<H", scales_b, (r * n_grp + g) * 2, 0)
                continue
            base_sc = amax / 127.0
            best_h = f32_to_f16_bits(base_sc)
            best_err = float("inf")
            best_q = [0] * 32
            for ci in range(n_cands):
                m = 1.0 if n_cands == 1 else (1.0 + 0.5 * (ci / float(n_cands - 1)))
                cand_h = f32_to_f16_bits(base_sc / m)
                sc = f16_bits_to_f32(cand_h)
                if sc <= 0.0:
                    continue
                err = 0.0
                cand_q = [0] * 32
                for i in range(32):
                    qv = max(-127, min(127, int(round(float(wg[i]) / sc))))
                    cand_q[i] = qv
                    diff = float(wg[i]) - sc * qv
                    hw = float(dg[i]) if dg is not None else 1.0
                    err += hw * diff * diff
                if err < best_err:
                    best_err = err
                    best_h = cand_h
                    best_q = cand_q
            for _ in range(n_als):
                num = 0.0
                den = 0.0
                for i in range(32):
                    hw = float(dg[i]) if dg is not None else 1.0
                    num += hw * float(wg[i]) * best_q[i]
                    den += hw * best_q[i] * best_q[i]
                if den <= 1e-30 or num <= 0.0:
                    break
                new_h = f32_to_f16_bits(num / den)
                sc = f16_bits_to_f32(new_h)
                if sc <= 0.0:
                    break
                err = 0.0
                cand_q = [0] * 32
                for i in range(32):
                    qv = max(-127, min(127, int(round(float(wg[i]) / sc))))
                    cand_q[i] = qv
                    diff = float(wg[i]) - sc * qv
                    hw = float(dg[i]) if dg is not None else 1.0
                    err += hw * diff * diff
                if err < best_err - 1e-24:
                    best_err = err
                    best_h = new_h
                    best_q = cand_q
                else:
                    break
            struct.pack_into("<H", scales_b, (r * n_grp + g) * 2, best_h)
            for i in range(32):
                codes_b[k0 + i] = best_q[i] & 0xFF
    return bytes(codes_b), bytes(scales_b)


def dequant_int8_g32(codes: bytes, scales: bytes, rows: int, cols: int) -> List[float]:
    n_grp = cols // 32
    q_i8 = struct.unpack(f"<{rows * cols}b", codes)
    s_u16 = struct.unpack(f"<{rows * n_grp}H", scales)
    out = [0.0] * (rows * cols)
    for r in range(rows):
        for g in range(n_grp):
            sc = f16_bits_to_f32(s_u16[r * n_grp + g])
            k0 = r * cols + g * 32
            for i in range(32):
                out[k0 + i] = q_i8[k0 + i] * sc
    return out


def pack_bf16_c12(bf16_raw: bytes, lib: Optional[ctypes.CDLL] = None) -> bytes:
    """Lossless C12 12.25-bit BF16 exponent-mantissa packing (gufo #2002).
    Bit-exact 0-ULP roundtrip on all 65,536 BF16 bit patterns; -23.4% size on BF16 weights.
    """
    if len(bf16_raw) == 0 or (len(bf16_raw) % 2) != 0:
        raise ValueError(f"pack_bf16_c12 expects non-empty even-length BF16 bytes, got {len(bf16_raw)}")
    n_elems = len(bf16_raw) // 2
    if lib is not None and hasattr(lib, "sioq_bf16_c12_encode"):
        max_fn = lib.sioq_bf16_c12_max_bytes
        max_fn.argtypes = [ctypes.c_size_t]
        max_fn.restype = ctypes.c_size_t
        cap = int(max_fn(n_elems))
        in_arr = (ctypes.c_uint16 * n_elems).from_buffer_copy(bf16_raw)
        out_buf = (ctypes.c_uint8 * cap)()
        out_len = ctypes.c_size_t(0)
        enc_fn = lib.sioq_bf16_c12_encode
        enc_fn.argtypes = [
            ctypes.POINTER(ctypes.c_uint16), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        enc_fn.restype = ctypes.c_int
        rc = enc_fn(in_arr, n_elems, out_buf, cap, ctypes.byref(out_len))
        if rc != 0:
            raise RuntimeError(f"sioq_bf16_c12_encode failed: {rc}")
        return ctypes.string_at(out_buf, int(out_len.value))

    u16s = struct.unpack(f"<{n_elems}H", bf16_raw)
    n_blocks = (n_elems + 31) // 32
    base_exps = bytearray(n_blocks)
    delta4 = bytearray(n_blocks * 16)
    sign_mant = bytearray(n_elems)
    esc = bytearray()
    for b in range(n_blocks):
        i0 = b * 32
        lim = min(32, n_elems - i0)
        max_e = 0
        for i in range(lim):
            e = (u16s[i0 + i] >> 7) & 0xFF
            if max_e < e < 255:
                max_e = e
        base_exps[b] = max_e
        d4_off = b * 16
        for i in range(lim):
            w = u16s[i0 + i]
            e = (w >> 7) & 0xFF
            sign_mant[i0 + i] = ((w >> 8) & 0x80) | (w & 0x7F)
            if e == 0:
                nib = 14
            elif e <= max_e and (max_e - e) <= 13:
                nib = max_e - e
            else:
                nib = 15
                esc.append(e)
            if i & 1:
                delta4[d4_off + (i >> 1)] |= (nib << 4)
            else:
                delta4[d4_off + (i >> 1)] |= nib
    hdr = struct.pack("<IHHQ", SIOQ_BF16_C12_MAGIC, 1, 0, n_elems)
    return hdr + bytes(base_exps) + bytes(delta4) + bytes(sign_mant) + struct.pack("<I", len(esc)) + bytes(esc)


def unpack_bf16_c12(blob: bytes, n_elems: Optional[int] = None, lib: Optional[ctypes.CDLL] = None) -> bytes:
    """Bit-exact 0-ULP decoder for C12 12.25-bit packed BF16 blobs."""
    if len(blob) < 20:
        raise ValueError("Truncated C12 blob")
    magic, version, flags, hdr_n = struct.unpack_from("<IHHQ", blob, 0)
    if magic != SIOQ_BF16_C12_MAGIC or version != 1 or flags != 0:
        raise ValueError(f"Bad C12 header: magic=0x{magic:08x}, version={version}, flags={flags}")
    if n_elems is not None and int(n_elems) != int(hdr_n):
        raise ValueError(f"C12 element count mismatch: header={hdr_n}, expected={n_elems}")
    ne = int(hdr_n)
    if lib is not None and hasattr(lib, "sioq_bf16_c12_decode"):
        in_arr = (ctypes.c_uint8 * len(blob)).from_buffer_copy(blob)
        out_u16 = (ctypes.c_uint16 * ne)()
        dec_fn = lib.sioq_bf16_c12_decode
        dec_fn.argtypes = [
            ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
            ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint16),
        ]
        dec_fn.restype = ctypes.c_int
        rc = dec_fn(in_arr, len(blob), ne, out_u16)
        if rc != 0:
            raise RuntimeError(f"sioq_bf16_c12_decode failed: {rc}")
        return ctypes.string_at(out_u16, ne * 2)

    n_blocks = (ne + 31) // 32
    off_base = 16
    off_d4 = off_base + n_blocks
    off_sm = off_d4 + n_blocks * 16
    off_ec = off_sm + ne
    off_eb = off_ec + 4
    if len(blob) < off_eb:
        raise ValueError("Truncated C12 payload")
    esc_count = struct.unpack_from("<I", blob, off_ec)[0]
    if off_eb + esc_count > len(blob):
        raise ValueError("Truncated C12 escape stream")
    out_u16 = [0] * ne
    esc_pos = 0
    for b in range(n_blocks):
        i0 = b * 32
        lim = min(32, ne - i0)
        max_e = blob[off_base + b]
        d4_off = off_d4 + b * 16
        for i in range(lim):
            by = blob[d4_off + (i >> 1)]
            nib = (by >> 4) if (i & 1) else (by & 0x0F)
            if nib <= 13:
                exp = max_e - nib
            elif nib == 14:
                exp = 0
            else:
                if esc_pos >= esc_count:
                    raise ValueError("C12 escape stream underflow")
                exp = blob[off_eb + esc_pos]
                esc_pos += 1
            sm = blob[off_sm + i0 + i]
            out_u16[i0 + i] = ((sm & 0x80) << 8) | (exp << 7) | (sm & 0x7F)
    if esc_pos != esc_count:
        raise ValueError("C12 trailing escape bytes")
    return struct.pack(f"<{ne}H", *out_u16)


def _pack_nvfp4_imatrix_als_via_c(
    lib: ctypes.CDLL,
    vals: Sequence[float],
    rows: int,
    cols: int,
    imatrix_diag: Optional[Sequence[float]] = None,
    scale_search_cands: int = 8,
    als_iters: int = 4,
) -> Tuple[bytes, bytes, bytes]:
    n_el = rows * cols
    _owner, f_ptr = _as_f32_cptr(vals, n_el)
    if imatrix_diag is not None and len(imatrix_diag) == cols:
        d_arr = (ctypes.c_double * cols)(*[float(x) for x in imatrix_diag])
        d_ptr = d_arr
    else:
        d_arr = None
        d_ptr = None
    c_len = rows * (cols // 2)
    s_len = rows * (cols // 16)
    codes = (ctypes.c_uint8 * c_len)()
    scales = (ctypes.c_uint8 * s_len)()
    t_scale = ctypes.c_float(1.0)
    fn = lib.sioq_nvfp4_imatrix_als_encode
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double),
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
    ]
    fn.restype = ctypes.c_int
    rc = fn(f_ptr, d_ptr, rows, cols, int(scale_search_cands), int(als_iters), codes, scales, ctypes.byref(t_scale))
    if rc != 0:
        raise RuntimeError(f"sioq_nvfp4_imatrix_als_encode failed: {rc}")
    scales_with_hdr = struct.pack("<f", float(t_scale.value)) + ctypes.string_at(scales, s_len)
    return ctypes.string_at(codes, c_len), scales_with_hdr, b""


def _pack_trellis_g128_als_via_c(
    lib: ctypes.CDLL,
    conv_mod: Any,
    vals: Sequence[float],
    rows: int,
    cols: int,
    rate_q4: int,
    codebook: int,
    scale_mode: int,
    rot_mode: int,
    seed_l: int,
    seed_r: int,
    state_bits: int = 12,
    imatrix_diag: Optional[Sequence[float]] = None,
    scale_search_cands: int = 8,
    als_iters: int = 3,
    strict_even_only: bool = True,
) -> Tuple[bytes, bytes, Dict[str, float]]:
    n_el = rows * cols
    _owner, f_ptr = _as_f32_cptr(vals, n_el)
    if imatrix_diag is not None and len(imatrix_diag) == cols:
        d_arr = (ctypes.c_double * cols)(*[float(x) for x in imatrix_diag])
        d_ptr = d_arr
    else:
        d_arr = None
        d_ptr = None
    grp_bytes = int(lib.sioq_ring128_group_bytes(rate_q4))
    out_bytes = (rows // 32) * (cols // 128) * grp_bytes
    sc_fn = lib.sioq_trellis_g128_scale_bytes
    sc_fn.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int]
    sc_fn.restype = ctypes.c_size_t
    sc_bytes = int(sc_fn(rows, cols, scale_mode))
    striped = (ctypes.c_uint8 * out_bytes)()
    scales = (ctypes.c_uint8 * sc_bytes)()
    cfg = conv_mod.SioqTrellisCfg(
        rate_q4=rate_q4,
        state_bits=state_bits,
        codebook=codebook,
        open_chain=False,
        max_closures=3,
        scale_override=0.0,
    )
    stats = conv_mod.SioqTrellisStats()
    fn = lib.sioq_trellis_encode_matrix_g128_als
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double),
        ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(conv_mod.SioqTrellisCfg), ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_bool,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(conv_mod.SioqTrellisStats),
    ]
    fn.restype = ctypes.c_int
    rc = fn(
        f_ptr, d_ptr, rows, cols, ctypes.byref(cfg), scale_mode, rot_mode,
        seed_l, seed_r, int(scale_search_cands), int(als_iters), bool(strict_even_only),
        striped, scales, ctypes.byref(stats),
    )
    if rc != 0:
        raise RuntimeError(f"sioq_trellis_encode_matrix_g128_als(rate_q4={rate_q4}, sm={scale_mode}) failed: {rc}")
    return ctypes.string_at(striped, out_bytes), ctypes.string_at(scales, sc_bytes), {
        "mse": float(stats.mse),
        "snr_db": float(stats.snr_db),
    }


# =============================================================================
# Sensitivity-Aware Tier Selection & Streaming Safetensors -> .sioq Packer
# =============================================================================

# Fail-closed protected BF16 patterns (AngelSlim #418 + spark-quant-lab #1 + ling-32-flash-spark d4fc91c):
# Always kept exact BF16 regardless of --dense-trunk-int8-g32, --rate-plan-json, or --role!
# Note: explicitly matches moe.gate / mlp.gate / ffn.gate / block_sparse_moe.gate / dspark.gate routers
# and bare *.gate / *.gate.weight WITHOUT matching gate_proj or gate_up_proj.
PROTECTED_BF16_PATTERNS: Tuple[str, ...] = (
    r"norm",
    r"router",
    r"(?:^|\.)(?:moe|mlp|ffn|block_sparse_moe|dspark)\.gate(?:\.weight)?$",
    r"(?:^|\.)gate(?:\.weight)?$",
    r"e_score_correction_bias",
    r"eh_proj",
    r"fc_hidden",
    r"fc_embedding",
    r"enorm",
    r"hnorm",
    r"sink",
    r"bias",
    r"embed_tokens",
    r"rotary",
    r"inv_freq",
    r"a_log",
    r"dt_bias",
    r"conv1d",
    r"attn_hyper_connection",
    r"mlp_hyper_connection",
    r"hyper_connection_mixer",
    r"(?:^|\.)hc_",
    r"in_proj_a",
    r"in_proj_b",
    r"model\.visual",
)

_SENSITIVE_RE = re.compile("|".join(f"(?:{p})" for p in PROTECTED_BF16_PATTERNS), re.IGNORECASE)
_DRAFTER_ADAPTER_RE = re.compile(r"(?:fc_hidden|fc_embedding|eh_proj)", re.IGNORECASE)
_SHARED_OR_OUT_RE = re.compile(r"(?:shared_expert|o_proj|out_proj)", re.IGNORECASE)
_EXPERT_RE = re.compile(
    r"(?:(?<!shared_)experts\.|switch_mlp\.|block_sparse_moe\.experts)",
    re.IGNORECASE,
)
# Dense trunk projections eligible for --dense-trunk-int8-g32 (inkling-2-small-tp2 a06e959: +0.0012 KLD).
# Strictly excludes routed experts, moe.gate routers, dspark.eh_proj, norms, embeddings, and lm_head.
_DENSE_TRUNK_INT8_G32_RE = re.compile(
    r"(?:^|\.)(?:wq_a|q_a_proj|wkv(?:_[ab])?(?:_proj)?|kv_a_proj(?:_with_mqa)?|wq_b|q_b_proj|kv_b_proj|wk_b|wv_b"
    r"|wo_a|wo_b|o_proj|q_proj|k_proj|v_proj|qkv_proj"
    r"|shared_experts?\.(?:w[123]|gate_proj|up_proj|down_proj)"
    r"|compressor\.(?:wkv|wgate)|indexer\.(?:wk|wq_b)|engram\.wkv)(?:\.weight)?$",
    re.IGNORECASE,
)


def _matches_ignore_pattern(name: str, pattern: str) -> bool:
    pat = pattern.strip()
    if not pat:
        return False
    if any(ch in pat for ch in ("*", "?", "[")):
        if fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(name.lower(), pat.lower()):
            return True
    if pat in name or pat.lower() in name.lower():
        return True
    try:
        if re.search(pat, name, re.IGNORECASE):
            return True
    except re.error:
        pass
    return False


def is_protected_bf16_tensor(
    name: str,
    shape: Sequence[int],
    ignore_layers: Optional[Sequence[str]] = None,
    role: str = "target",
) -> bool:
    """Fail-closed check (AngelSlim #418): returns True if tensor MUST remain exact BF16."""
    if len(shape) < 2:
        return True
    if _SENSITIVE_RE.search(name):
        return True
    if role == "drafter" and _DRAFTER_ADAPTER_RE.search(name):
        return True
    if ignore_layers:
        for pat in ignore_layers:
            if _matches_ignore_pattern(name, pat):
                return True
    return False


def validate_even_rate_q4(rate_q4: int, has_imatrix: bool = False) -> None:
    """Hard Quantization Guardrail: strictly even rate_q4 only; never unweighted 1.00 bpw."""
    if (rate_q4 & 1) != 0:
        raise ValueError(
            f"Hard guardrail violation: odd rate_q4={rate_q4} (e.g. 9, 11, 13) is forbidden; "
            "use strictly even rate_q4 in {6, 8, 12} (or weighted 4/10)."
        )
    if rate_q4 == 4 and not has_imatrix:
        raise ValueError(
            "Hard guardrail violation: unweighted 1.00 bpw (rate_q4=4) is forbidden without imatrix/Hessian weights."
        )


def is_identity_dominant_matrix(vals: Sequence[float], rows: int, cols: int, threshold: float = 0.50) -> Tuple[bool, float]:
    """W4 detector: measure ||diag(W)||_F^2 / ||W||_F^2 on square/block-square projections."""
    if rows < 16 or cols < 16:
        return False, 0.0
    if rows != cols and (rows % cols != 0) and (cols % rows != 0):
        return False, 0.0
    if _np is not None:
        w = _np.asarray(vals, dtype=_np.float64).reshape(rows, cols)
        tot = float(_np.sum(w * w))
        if tot <= 1e-24:
            return False, 0.0
        d = min(rows, cols)
        diag_sq = 0.0
        if rows == cols:
            diag_sq = float(_np.sum(_np.diag(w) ** 2))
        elif cols > rows and cols % rows == 0:
            for b in range(cols // rows):
                diag_sq += float(_np.sum(_np.diag(w[:, b * rows:(b + 1) * rows]) ** 2))
        elif rows > cols and rows % cols == 0:
            for b in range(rows // cols):
                diag_sq += float(_np.sum(_np.diag(w[b * cols:(b + 1) * cols, :]) ** 2))
        frac = diag_sq / tot
        return frac >= threshold, frac
    tot = sum(float(v) * float(v) for v in vals)
    if tot <= 1e-24:
        return False, 0.0
    d = min(rows, cols)
    diag_sq = sum(float(vals[i * cols + i]) ** 2 for i in range(d))
    frac = diag_sq / tot
    return frac >= threshold, frac


def classify_tensor_tier(
    name: str,
    shape: Sequence[int],
    dense_tier: str,
    expert_tier: str,
    rate_plan: Optional[Dict[str, Any]] = None,
    optimize: Optional[str] = None,
    role: str = "target",
    dense_trunk_int8_g32: bool = False,
    ignore_layers: Optional[Sequence[str]] = None,
) -> str:
    """Enforce SiOQ v0.9.6+ packaging, P5 dense-trunk INT8-g32 & AngelSlim #418 guardrails:
    - 1D tensors, norms, moe.gate/mlp.gate routers, dspark.eh_proj, sinks, biases, embeddings,
      HC mixers, in_proj_a/b, vision, and any `ignore_layers` match -> strictly exact BF16 (fail-closed!).
    - `--dense-trunk-int8-g32`: routes dense trunk projections (wq_a, wkv, wq_b, wo_a, wo_b,
      shared_expert, compressor, indexer, engram.wkv) to symmetric INT8-g32 while strictly
      exempting routers, dspark.eh_proj, norms, embeddings, and lm_head.
    - lm_head -> >= 8 bpw floor in quality/both modes (HI8/MXFP8/Q8_g64; >= 6b otherwise).
    - shared_expert / o_proj / out_proj -> >= 6 bpw floor in quality/both modes.
    - Optional W2 `--rate-plan-json` per-tensor/per-projection overrides.
    """
    if is_protected_bf16_tensor(name, shape, ignore_layers=ignore_layers, role=role):
        return "BF16"
    rows = 1
    for d in shape[:-1]:
        rows *= int(d)
    cols = int(shape[-1])

    # W2 per-tensor or per-(layer, projection_kind) override lookup from rate_plan.json
    target = None
    if rate_plan is not None:
        tensors_map = rate_plan.get("tensors", rate_plan)
        if isinstance(tensors_map, dict) and name in tensors_map:
            entry = tensors_map[name]
            if isinstance(entry, str):
                target = entry
            elif isinstance(entry, dict) and entry.get("tier"):
                target = str(entry["tier"])
        if target is None and isinstance(rate_plan.get("layer_kind_rates"), dict) and _EXPERT_RE.search(name):
            m_li = re.search(r"layers\.(\d+)\.", name)
            if m_li:
                lk_layer = rate_plan["layer_kind_rates"].get(m_li.group(1))
                if isinstance(lk_layer, dict):
                    lname = name.lower()
                    kind = (
                        "down" if ("down_proj" in lname or ".w2." in lname or lname.endswith(".w2")) else
                        ("gate" if ("gate_proj" in lname or ".w1." in lname or lname.endswith(".w1")) else
                         ("up" if ("up_proj" in lname or ".w3." in lname or lname.endswith(".w3")) else None))
                    )
                    if kind and kind in lk_layer and isinstance(lk_layer[kind], dict) and lk_layer[kind].get("tier"):
                        target = str(lk_layer[kind]["tier"])
    if target is None:
        if dense_trunk_int8_g32 and "lm_head" in name.lower():
            # --dense-trunk-int8-g32 strictly exempts lm_head (stays exact BF16).
            target = "BF16"
        elif (
            dense_trunk_int8_g32
            and not _EXPERT_RE.search(name)
            and _DENSE_TRUNK_INT8_G32_RE.search(name)
        ):
            target = "INT8_G32"
        else:
            target = expert_tier if _EXPERT_RE.search(name) else dense_tier

    low_tiers = (
        "HI4_ROW_U4", "HI4_G128_U4", "HSQ4_UNIF_G8", "HSQ4_GAUSS_G16",
        "NVFP4", "MXFP4", "Q4_g64", "PRQ_I8", "PRQ_FP4",
    )
    if "lm_head" in name.lower():
        if dense_trunk_int8_g32 and target == "INT8_G32":
            target = "BF16"
        if optimize in ("quality", "both") and target not in ("BF16", "L0_BF16_TOP3", "HI8", "MXFP8", "Q8_g64"):
            target = "MXFP8" if target in ("E2M3", "E3M2", "NVFP4", "MXFP4") else ("Q8_g64" if target.startswith("Q") else "HI8")
        elif target in low_tiers or target.startswith(("POP25_", "CPT_", "CURVETQ_")):
            target = "HI8" if target.startswith(("HI", "HSQ", "POP", "CPT", "CURVETQ", "PRQ_I8")) else "E2M3"
    elif optimize in ("quality", "both") and _SHARED_OR_OUT_RE.search(name) and not _EXPERT_RE.search(name):
        if target in low_tiers or target.startswith(("POP25_", "CPT_", "CURVETQ_")):
            target = "E2M3" if target in ("NVFP4", "MXFP4", "PRQ_FP4") else ("Q6_g64" if target.startswith("Q") else "HI6")

    if target in ("HI8", "HI6", "HI4_ROW_U4", "HI4_G128_U4", "HSQ4_UNIF_G8", "HSQ4_GAUSS_G16") and (cols % 128 != 0):
        return "BF16"
    if (target.startswith(("POP25_", "CPT_", "CURVETQ_"))) and (rows % 128 != 0 or cols % 128 != 0):
        return "BF16"
    if target in ("PRQ_I8", "PRQ_FP4") and (cols % 8 != 0):
        return "BF16"
    if target in ("Q4_g64", "Q6_g64", "Q8_g64") and (cols % 64 != 0):
        return "BF16"
    if target in ("E2M3", "E3M2", "MXFP8", "MXFP4", "INT8_G32") and (cols % 32 != 0):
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
    cpt_rotation: str = "auto",
    act_mode: str = "auto",
    trellis_scale: str = "tile128",
    hessian_full_path: Optional[Union[str, Path]] = None,
    hessian_passes: Optional[int] = None,
    rate_plan_path: Optional[Union[str, Path]] = None,
    role: str = "target",
    target_sioq_path: Optional[Union[str, Path]] = None,
    dense_trunk_int8_g32: bool = False,
    ignore_layers: Optional[Sequence[str]] = None,
    imatrix_als: bool = False,
    scale_search_cands: int = 8,
    als_iters: int = 3,
    strict_even_rates: bool = False,
) -> Dict[str, Any]:
    """Stream one or more safetensors files into a page-aligned v0.9.5 .sioq container
    for target silicon ABI (`canonical`, `nax`, `sm12x`, `sm89`, `gfx115x`, ...) with
    optional `--optimize speed|quality|both`, `--target-bpw`, `--cpt-rotation auto|none|h128`
    (automatic kurtosis + row-RMS-ratio gate for CurveTQ vs CPT), `--act-mode auto|i8-rot|i8-blk128`
    (Block-128 TP-invariant A8 activations), `--trellis-scale tile128|row-u4-g128|g128-f16`,
    `--hessian-full` (full H_in + optional H_out two-sided LDLQ), library-computed
    `weights_sha256`, CRC32C verification, optional atomic per-tensor resumable staging,
    optional GPU 12b/16b Viterbi + LS scale refit, diagonal-Hessian calibration,
    and `.sioq-scales` healing."""
    import sioq_convert as conv

    if abi not in ABI_NAME_TO_ENUM:
        raise ValueError(f"Unsupported ABI '{abi}'. Choose from {sorted(ABI_NAME_TO_ENUM.keys())}")
    if cpt_rotation not in CPT_ROTATION_MODES:
        raise ValueError(f"Unsupported cpt_rotation '{cpt_rotation}'. Choose from {CPT_ROTATION_MODES}")
    if act_mode not in ACT_MODES:
        raise ValueError(f"Unsupported act_mode '{act_mode}'. Choose from {ACT_MODES}")
    if trellis_scale not in TRELLIS_SCALE_MODES:
        raise ValueError(f"Unsupported trellis_scale '{trellis_scale}'. Choose from {TRELLIS_SCALE_MODES}")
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
    h_full_npz = None
    if hessian_full_path is not None:
        if _np is None:
            raise RuntimeError("--hessian-full requires NumPy to load .npz Hessian archives")
        h_full_npz = _HessianArchive(hessian_full_path)
    rate_plan_map: Optional[Dict[str, Any]] = None
    if rate_plan_path is not None:
        rate_plan_map = json.loads(Path(rate_plan_path).read_text(encoding="utf-8"))
    drafter_target_sha: Optional[bytes] = None
    if role == "drafter" and target_sioq_path is not None:
        lib_tmp = conv.load_libsioq(lib_path)
        tr = ctypes.c_void_p()
        rc_t = lib_tmp.sioq_reader_open(str(target_sioq_path).encode("utf-8"), ctypes.byref(tr))
        if rc_t != 0:
            raise RuntimeError(f"Failed to open --target-sioq '{target_sioq_path}': {rc_t}")
        try:
            sha_buf = (ctypes.c_uint8 * 32)()
            if not lib_tmp.sioq_reader_weights_sha256(tr, sha_buf):
                rc_s = lib_tmp.sioq_compute_weights_sha256(tr, sha_buf)
                if rc_s != 0:
                    raise RuntimeError(f"Failed to read target weights_sha256: {rc_s}")
            drafter_target_sha = bytes(sha_buf)
        finally:
            lib_tmp.sioq_reader_close(tr)
    eff_hessian_passes = int(hessian_passes) if hessian_passes is not None else (2 if optimize in ("quality", "both") else 1)
    used_hessian = False
    use_blk128_act = (act_mode == "i8-blk128") or (act_mode == "auto" and trellis_scale in ("row-u4-g128", "g128-f16"))
    i8_act_enum = SIOQ_ACT_I8_BLK128 if use_blk128_act else SIOQ_ACT_I8_ROT
    trellis_sm_enum = (
        SIOQ_SCALE_TRELLIS_G128_F16 if trellis_scale == "g128-f16"
        else (SIOQ_SCALE_TRELLIS_ROW_U4_G128 if trellis_scale == "row-u4-g128" else SIOQ_SCALE_TILE128_FP16)
    )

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
        if drafter_target_sha is not None:
            lib.sioq_writer_set_drafter_target_sha256.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8)]
            lib.sioq_writer_set_drafter_target_sha256.restype = ctypes.c_int
            d_arr = (ctypes.c_uint8 * 32)(*drafter_target_sha)
            rc = lib.sioq_writer_set_drafter_target_sha256(writer, d_arr)
            if rc != 0:
                lib.sioq_writer_close(writer)
                if gpu_enc is not None:
                    gpu_enc.close()
                raise RuntimeError(f"sioq_writer_set_drafter_target_sha256 failed: {rc}")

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
                tier_name = classify_tensor_tier(
                    name, shape, d_tier, e_tier,
                    rate_plan=rate_plan_map, optimize=optimize, role=role,
                    dense_trunk_int8_g32=dense_trunk_int8_g32,
                    ignore_layers=ignore_layers,
                )
                # W4: Drafter automatic identity-dominant projection protection
                if role == "drafter" and tier_name not in ("BF16", "L0_BF16_TOP3") and len(shape) == 2:
                    vals_chk = _raw_to_f32_list(dtype, raw)
                    is_id, _ = is_identity_dominant_matrix(vals_chk, int(shape[0]), int(shape[1]))
                    if is_id:
                        tier_name = "BF16"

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
                        # v0.9.6: Shared per-input-site rot_seed_right (cuts online FWHT launches 3x:
                        # q/k/v share one seed, gate/up share one seed, routed experts share one per-layer seed).
                        base_layer_seed = (SIOQ_V09_SEED_BASE ^ ((layer_id + 1) * 0x9E3779B97F4A7C15)) & ((1 << 64) - 1)
                        if is_expert:
                            rot_seed = base_layer_seed | 1
                        else:
                            lname = name.lower()
                            if re.search(r"(?:^|\.)(?:q_proj|k_proj|v_proj|qkv_proj|q_a_proj|kv_a_proj)(?:\.weight)?$", lname):
                                site_tag = f"L{layer_id}:attn_qkv"
                            elif re.search(r"(?:^|\.)(?:gate_proj|up_proj|gate_up_proj|w1|w3)(?:\.weight)?$", lname):
                                site_tag = f"L{layer_id}:mlp_gu"
                            else:
                                site_tag = name
                            name_h = int.from_bytes(hashlib.sha256(site_tag.encode("utf-8")).digest()[:8], "little")
                            rot_seed = (base_layer_seed ^ name_h) | 1

                        # v0.9.6: Under --act-mode auto, Col-TP (q/k/v/gate/up) uses zero-drain SIOQ_ACT_I8_ROT
                        # and Row-TP (o_proj/out_proj/down_proj/gdn_out/w2) uses TP-invariant SIOQ_ACT_I8_BLK128.
                        is_row_tp = bool(re.search(
                            r"(?:^|\.)(?:o_proj|out_proj|down_proj|gdn_out|c_proj|wo|w2|fc2)(?:\.weight)?$",
                            name, re.IGNORECASE,
                        ))
                        if act_mode == "i8-blk128":
                            tensor_i8_act = SIOQ_ACT_I8_BLK128
                        elif act_mode == "i8-rot":
                            tensor_i8_act = SIOQ_ACT_I8_ROT
                        else:
                            tensor_i8_act = SIOQ_ACT_I8_BLK128 if (is_row_tp or use_blk128_act) else SIOQ_ACT_I8_ROT

                        if tier_name in ("HI8", "HI6", "HI4_ROW_U4", "HI4_G128_U4"):
                            use_hwide = bool(_HWIDE_TENSOR_RE.search(name))
                            rot_mode = SIOQ_ROT_HWIDE if use_hwide else SIOQ_ROT_H128
                            data_b, scale_b = _pack_hi_via_c(lib, vals, rows, cols, tier_name, rot_mode, rot_seed)
                            desc.act_mode = tensor_i8_act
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
                                desc.scale_mode = SIOQ_SCALE_HI_G128_F16
                                desc.rate_q4 = 25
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
                            if strict_even_rates:
                                validate_even_rate_q4(rate_q4, has_imatrix=(h_diag is not None))
                            if h_diag is not None:
                                used_hessian = True
                            h_in_key = f"{name}.H"
                            if h_full_npz is not None and h_in_key in h_full_npz:
                                used_hessian = True
                                h_out_m, diag_h_out = _resolve_h_out_for_tensor(h_full_npz, name, rows)
                                data_b, scale_b = _pack_trellis_hessian_2sided_via_c(
                                    lib, conv, vals, h_full_npz[h_in_key], h_out_m,
                                    rows, cols, rate_q4, SIOQ_CB_POP25, seed_l, rot_seed,
                                    state_bits=state_bits, num_passes=eff_hessian_passes,
                                    scale_mode=trellis_sm_enum, no_rotation=False,
                                    diag_h_out_f64=diag_h_out,
                                )
                            elif trellis_sm_enum != SIOQ_SCALE_TILE128_FP16 and imatrix_als:
                                data_b, scale_b, _ = _pack_trellis_g128_als_via_c(
                                    lib, conv, vals, rows, cols, rate_q4, SIOQ_CB_POP25,
                                    trellis_sm_enum, SIOQ_ROT_H128, seed_l, rot_seed,
                                    state_bits=state_bits, imatrix_diag=h_diag,
                                    scale_search_cands=scale_search_cands, als_iters=als_iters,
                                    strict_even_only=strict_even_rates,
                                )
                            elif trellis_sm_enum != SIOQ_SCALE_TILE128_FP16:
                                data_b, scale_b = _pack_trellis_g128_via_c(
                                    lib, conv, vals, rows, cols, rate_q4, SIOQ_CB_POP25,
                                    trellis_sm_enum, SIOQ_ROT_H128, seed_l, rot_seed,
                                    state_bits=state_bits, h_diag=h_diag,
                                )
                            else:
                                data_b, scale_b = _pack_pop25_via_c(
                                    lib, conv, vals, rows, cols, rate_q4, seed_l, rot_seed,
                                    state_bits=state_bits, gpu_enc=gpu_enc, h_diag=h_diag,
                                )
                            desc.tier = SIOQ_TIER_TRELLIS_I8
                            desc.act_mode = tensor_i8_act
                            desc.rotation = SIOQ_ROT_H128
                            desc.scale_mode = trellis_sm_enum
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
                            h_in_key = f"{name}.H"
                            if h_full_npz is not None and h_in_key in h_full_npz:
                                used_hessian = True
                                data_b, scale_b = _pack_hsq4_hessian_via_c(
                                    lib, vals, h_full_npz[h_in_key], rows, cols, sm, rot_mode, rot_seed
                                )
                            else:
                                data_b, scale_b = _pack_hsq4_via_c(lib, vals, rows, cols, sm, rot_mode, rot_seed)
                            desc.tier = SIOQ_TIER_HSQ4
                            desc.act_mode = tensor_i8_act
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
                            desc.act_mode = SIOQ_ACT_BF16 if fp4_m else (tensor_i8_act if (cols % 128 == 0) else SIOQ_ACT_I8_ROT)
                            desc.rotation = rot_mode
                            desc.scale_mode = SIOQ_SCALE_HI_ROW_F16
                            desc.rate_q4 = 8
                            desc.rot_seed_right = rot_seed
                            if is_expert:
                                desc.reserved[0] = SIOQ_TFLAG_SHARED_MOE_SEED
                        elif tier_name in TRELLIS_V093_SPEC:
                            rate_q4, cb_id, default_norot = TRELLIS_V093_SPEC[tier_name]
                            h_diag = h_diag_map.get(name)
                            if strict_even_rates:
                                validate_even_rate_q4(rate_q4, has_imatrix=(h_diag is not None))
                            if tier_name.startswith("CURVETQ_"):
                                norot_ctq = (cpt_rotation != "h128")
                            elif cpt_rotation == "none":
                                norot_ctq = True
                            elif cpt_rotation == "h128":
                                norot_ctq = False
                            else:
                                # v0.9.4 automatic CurveTQ vs CPT kurtosis + row-RMS-ratio gate
                                auto_rot, _, _ = _cpt_auto_rotation_via_c(lib, vals, rows, cols)
                                norot_ctq = (auto_rot == SIOQ_ROT_NONE)
                            seed_l = (rot_seed ^ 0xA5A5A5A5A5A5A5A5) | 1
                            if h_diag is not None:
                                used_hessian = True
                            h_in_key = f"{name}.H"
                            rot_t = SIOQ_ROT_NONE if norot_ctq else SIOQ_ROT_H128
                            if h_full_npz is not None and h_in_key in h_full_npz:
                                used_hessian = True
                                h_out_m, diag_h_out = _resolve_h_out_for_tensor(h_full_npz, name, rows)
                                data_b, scale_b = _pack_trellis_hessian_2sided_via_c(
                                    lib, conv, vals, h_full_npz[h_in_key], h_out_m,
                                    rows, cols, rate_q4, cb_id,
                                    0 if norot_ctq else seed_l, 0 if norot_ctq else rot_seed,
                                    state_bits=state_bits, num_passes=eff_hessian_passes,
                                    scale_mode=trellis_sm_enum, no_rotation=norot_ctq,
                                    diag_h_out_f64=diag_h_out,
                                )
                            elif trellis_sm_enum != SIOQ_SCALE_TILE128_FP16 and imatrix_als:
                                data_b, scale_b, _ = _pack_trellis_g128_als_via_c(
                                    lib, conv, vals, rows, cols, rate_q4, cb_id,
                                    trellis_sm_enum, rot_t,
                                    0 if norot_ctq else seed_l, 0 if norot_ctq else rot_seed,
                                    state_bits=state_bits, imatrix_diag=h_diag,
                                    scale_search_cands=scale_search_cands, als_iters=als_iters,
                                    strict_even_only=strict_even_rates,
                                )
                            elif trellis_sm_enum != SIOQ_SCALE_TILE128_FP16:
                                data_b, scale_b = _pack_trellis_g128_via_c(
                                    lib, conv, vals, rows, cols, rate_q4, cb_id,
                                    trellis_sm_enum, rot_t,
                                    0 if norot_ctq else seed_l, 0 if norot_ctq else rot_seed,
                                    state_bits=state_bits, h_diag=h_diag,
                                )
                            else:
                                data_b, scale_b = _pack_trellis_v093_via_c(
                                    lib, conv, vals, rows, cols, rate_q4, cb_id, norot_ctq,
                                    seed_l, rot_seed, state_bits=state_bits, h_diag=h_diag,
                                )
                            desc.tier = SIOQ_TIER_TRELLIS_I8
                            desc.act_mode = (SIOQ_ACT_I8_BLK128 if (norot_ctq and act_mode == "auto") else tensor_i8_act) if cb_id != SIOQ_CB_CPT_FP8 else SIOQ_ACT_BF16
                            desc.rotation = rot_t
                            desc.scale_mode = trellis_sm_enum
                            desc.codebook = cb_id
                            desc.rate_q4 = rate_q4
                            desc.state_bits = state_bits
                            desc.rot_seed_left = 0 if norot_ctq else seed_l
                            desc.rot_seed_right = 0 if norot_ctq else rot_seed
                            tflags = (SIOQ_TFLAG_CURVETQ_NOROT if norot_ctq else 0) | (SIOQ_TFLAG_SHARED_MOE_SEED if (is_expert and not norot_ctq) else 0)
                            desc.reserved[0] = tflags
                        elif tier_name == "INT8_G32":
                            h_diag = h_diag_map.get(name)
                            if h_diag is not None:
                                used_hessian = True
                            data_b, scale_b = pack_int8_g32(
                                vals, rows, cols,
                                imatrix_diag=h_diag,
                                scale_search_cands=scale_search_cands if imatrix_als else 1,
                                als_iters=als_iters if imatrix_als else 0,
                                lib=lib,
                            )
                            desc.tier = SIOQ_TIER_HI8
                            desc.act_mode = SIOQ_ACT_BF16
                            desc.rotation = SIOQ_ROT_NONE
                            desc.scale_mode = SIOQ_SCALE_G32_FP16_A8
                            desc.rate_q4 = 34
                        elif tier_name == "MXFP4":
                            data_b, scale_b = pack_mxfp4(vals, rows, cols)
                            desc.tier = SIOQ_TIER_MXFP4
                            desc.scale_mode = SIOQ_SCALE_UE8M0_RAW
                            desc.rate_q4 = 17
                        elif tier_name == "NVFP4":
                            h_diag = h_diag_map.get(name)
                            if imatrix_als:
                                if h_diag is not None:
                                    used_hessian = True
                                data_b, scale_b, aux_b = _pack_nvfp4_imatrix_als_via_c(
                                    lib, vals, rows, cols,
                                    imatrix_diag=h_diag,
                                    scale_search_cands=scale_search_cands,
                                    als_iters=als_iters,
                                )
                            elif optimize in ("quality", "both") or h_diag is not None:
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
                        elif tier_name == "E3M2":
                            data_b, scale_b = _pack_fp6_e3m2_via_c(lib, vals, rows, cols)
                            desc.tier = SIOQ_TIER_FP6_E3M2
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
                        elif tier_name == "Q8_g64":
                            data_b, scale_b = _pack_affine_q8_g64_via_c(lib, vals, rows, cols)
                            desc.tier = SIOQ_TIER_AFFINE_Q8_G64
                            desc.scale_mode = SIOQ_SCALE_G64_AFFINE_SB16
                            desc.rate_q4 = 34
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
        if h_full_npz is not None:
            h_full_npz.close()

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
        "dense_trunk_int8_g32": bool(dense_trunk_int8_g32),
        "imatrix_als": bool(imatrix_als),
        "strict_even_rates": bool(strict_even_rates),
        "ignore_layers": list(ignore_layers) if ignore_layers else [],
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
            # AngelSlim #418 fail-closed post-pack manifest check: every protected / ignore_layers
            # tensor MUST be stored as exact SIOQ_TIER_NATIVE_BF16 in the finalized container.
            n_written = int(lib.sioq_reader_tensor_count(reader))
            for ti in range(n_written):
                dp = lib.sioq_reader_tensor_at(reader, ctypes.c_uint32(ti))
                d_w = dp.contents
                t_name = d_w.name.decode("utf-8", errors="replace").rstrip("\x00")
                t_shape = [int(d_w.rows), int(d_w.cols)] if int(d_w.rows) > 1 else [int(d_w.cols)]
                if is_protected_bf16_tensor(t_name, t_shape, ignore_layers=ignore_layers, role=role):
                    if int(d_w.tier) != SIOQ_TIER_NATIVE_BF16:
                        raise RuntimeError(
                            f"AngelSlim #418 guardrail violation: protected/ignored tensor '{t_name}' "
                            f"was quantized to tier={int(d_w.tier)} instead of BF16 (0)!"
                        )
            result["verified"] = True
            result["shard_count"] = int(lib.sioq_reader_shard_count(reader))
            result["verified_tensor_count"] = n_written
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
        help="v0.9.4 hardware-exact packing optimization goal: speed, quality, or both (Pareto best)",
    )
    parser.add_argument(
        "--target-bpw",
        type=float,
        default=None,
        help="Optional target bits/weight for --optimize (e.g., 16, 8, 6, 4, 3, 2.5, 2, 1.5)",
    )
    parser.add_argument(
        "--cpt-rotation",
        choices=list(CPT_ROTATION_MODES),
        default="auto",
        help="CPT trellis rotation mode: auto (v0.9.4 kurtosis+row-RMS gate), none (CurveTQ), or h128 (2-sided FWHT-128)",
    )
    parser.add_argument(
        "--act-mode",
        choices=list(ACT_MODES),
        default="auto",
        help="v0.9.5 INT8 activation quantization mode: auto, i8-rot (per-token), or i8-blk128 (per-K=128 block, TP-invariant)",
    )
    parser.add_argument(
        "--trellis-scale",
        choices=list(TRELLIS_SCALE_MODES),
        default="tile128",
        help="v0.9.5 trellis scale layout: tile128 (128x128 FP16), row-u4-g128 (+0.031 bpw), or g128-f16 (+0.125 bpw)",
    )
    parser.add_argument(
        "--hessian-full",
        default=None,
        help="v0.9.5 optional .npz full Hessian archive (<name>.H + optional <name>.H_out) for 2-sided LDLQ / HSQ4 LDLQ",
    )
    parser.add_argument(
        "--hessian-passes",
        type=int,
        default=None,
        help="v0.9.6+ W1 number of monotone two-sided LDLQ passes (default: 2 for quality/both, 1 for speed)",
    )
    parser.add_argument(
        "--rate-plan-json",
        default=None,
        help="v0.9.6 W2 per-tensor/per-projection MCKP rate plan JSON (from sioq_sensitivity.py)",
    )
    parser.add_argument(
        "--role",
        choices=("target", "drafter"),
        default="target",
        help="v0.9.6 W4 model role: target (default) or drafter (protects identity adapters & binds to --target-sioq)",
    )
    parser.add_argument(
        "--target-sioq",
        default=None,
        help="v0.9.6 W4 finalized target .sioq directory to bind drafter_target_sha256",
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
    parser.add_argument(
        "--dense-trunk-int8-g32",
        action="store_true",
        help="P5: quantize dense trunk (wq_a, wkv, wq_b, wo_a, wo_b, shared_expert, engram.wkv) to symmetric INT8-g32 while keeping moe.gate, dspark.eh_proj, norms, embeddings, and lm_head exempt",
    )
    parser.add_argument(
        "--ignore-layers",
        default=None,
        help="Comma-separated glob/regex/substring patterns locked to exact BF16 (AngelSlim #418 fail-closed enforcement)",
    )
    parser.add_argument(
        "--imatrix-als",
        action="store_true",
        help="P5: enable 8-candidate scale search (1.0-1.5x) + strict FP64 imatrix-ALS on CPT/NVFP4/INT8_G32",
    )
    parser.add_argument(
        "--scale-search-cands",
        type=int,
        default=8,
        help="P5: number of scale-search candidates spanning 1.0-1.5x (default: 8 when --imatrix-als is set)",
    )
    parser.add_argument(
        "--als-iters",
        type=int,
        default=3,
        help="P5: number of FP64 imatrix-ALS iterations (default: 3)",
    )
    parser.add_argument(
        "--strict-even-rates",
        action="store_true",
        help="P5 guardrail: reject odd rate_q4 (5,7,9,11,13) and unweighted 1.00 bpw (rate_q4=4)",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress progress summary")
    args = parser.parse_args(argv)

    tools_dir = str(Path(__file__).resolve().parent)
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)

    ignore_list = [p.strip() for p in args.ignore_layers.split(",") if p.strip()] if args.ignore_layers else None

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
        cpt_rotation=args.cpt_rotation,
        act_mode=args.act_mode,
        trellis_scale=args.trellis_scale,
        hessian_full_path=args.hessian_full,
        hessian_passes=args.hessian_passes,
        rate_plan_path=args.rate_plan_json,
        role=args.role,
        target_sioq_path=args.target_sioq,
        dense_trunk_int8_g32=args.dense_trunk_int8_g32,
        ignore_layers=ignore_list,
        imatrix_als=args.imatrix_als,
        scale_search_cands=args.scale_search_cands,
        als_iters=args.als_iters,
        strict_even_rates=args.strict_even_rates,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
