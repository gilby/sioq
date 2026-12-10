#!/usr/bin/env python3
"""
SiOQ v0.8.1 Streaming Multi-ABI Safetensors -> .sioq Model Packer.

Zero-copy mmap weight format and mixed-precision packaging/kernel packer supporting:
  - layout_abi = 1 (nax)     : Apple Silicon M5+ (16,384 B alignment)
  - layout_abi = 2 (msimd)   : Apple Silicon M1-M4 (16,384 B alignment)
  - layout_abi = 3 (sm12x)   : NVIDIA Blackwell Edge/Workstation sm_121a/sm_120 (4,096 B alignment)
  - layout_abi = 4 (gfx115x) : AMD RDNA 3.5 Strix Halo gfx1151 (4,096 B alignment)

Supported weight tiers:
  - NVFP4  (tier 5)  : OCP E2M1 nibbles + per-16 E4M3FN scales + FP32 tensor scale (4.50 bpw)
  - E2M3   (tier 20) : OCP 6-bit FP6 E2M3 + per-32 UE8M0 scales (6.25 bpw)
  - Q4_g64 (tier 21) : 4-bit unsigned affine s*q+b + per-64 fp16 (scale, bias) pairs (4.50 bpw)
  - Q6_g64 (tier 22) : 6-bit unsigned affine s*q+b + per-64 fp16 (scale, bias) pairs (6.50 bpw)
  - MXFP8  (tier 3)  : OCP FP8 E4M3FN + per-32 UE8M0 scales (8.25 bpw)
  - BF16   (tier 0)  : Lossless BF16 passthrough (norms, routers, sinks, embeddings, 1D tensors)

Pure Python 3 standard library implementation (zero mandatory third-party deps)
with CRC32C container verification via libsioq.
"""

from __future__ import annotations

import argparse
import array
import ctypes
import hashlib
import json
import math
import re
import struct
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

# =============================================================================
# Constants matching include/sioq_format.h (v0.7.0)
# =============================================================================

SIOQ_ABI_DEFAULT = 0
SIOQ_ABI_APPLE_NAX = 1
SIOQ_ABI_APPLE_MSIMD = 2
SIOQ_ABI_NV_SM12X = 3
SIOQ_ABI_AMD_GFX115X = 4

ABI_NAME_TO_ENUM: Dict[str, int] = {
    "nax": SIOQ_ABI_APPLE_NAX,
    "msimd": SIOQ_ABI_APPLE_MSIMD,
    "sm12x": SIOQ_ABI_NV_SM12X,
    "gfx115x": SIOQ_ABI_AMD_GFX115X,
}

ABI_DEFAULT_ALIGN: Dict[int, int] = {
    SIOQ_ABI_DEFAULT: 16384,
    SIOQ_ABI_APPLE_NAX: 16384,
    SIOQ_ABI_APPLE_MSIMD: 16384,
    SIOQ_ABI_NV_SM12X: 4096,
    SIOQ_ABI_AMD_GFX115X: 4096,
}

SIOQ_PROFILE_L0_LOSSLESS = 0
SIOQ_HDR_FLAG_WEIGHTS_SHA256 = 1 << 20

SIOQ_TIER_NATIVE_BF16 = 0
SIOQ_TIER_NATIVE_FP8_E4M3 = 3
SIOQ_TIER_NATIVE_MXFP4 = 4
SIOQ_TIER_NATIVE_NVFP4 = 5
SIOQ_TIER_NATIVE_FP6_E2M3 = 20
SIOQ_TIER_AFFINE_Q4_G64 = 21
SIOQ_TIER_AFFINE_Q6_G64 = 22

SIOQ_ACT_BF16 = 1
SIOQ_ROT_NONE = 0

SIOQ_SCALE_NONE = 0
SIOQ_SCALE_UE8M0_RAW = 2
SIOQ_SCALE_G16_E4M3_TENSOR = 9
SIOQ_SCALE_G64_AFFINE_SB16 = 10

SUPPORTED_TIERS = ("NVFP4", "E2M3", "Q6_g64", "Q4_g64", "MXFP8", "BF16")

DEFAULT_ABI_RECIPE: Dict[str, Tuple[str, str]] = {
    # (dense_trunk_and_lm_head_tier, routed_expert_tier)
    "sm12x": ("E2M3", "NVFP4"),
    "gfx115x": ("Q6_g64", "Q4_g64"),
    "nax": ("Q6_g64", "Q4_g64"),
    "msimd": ("Q6_g64", "Q4_g64"),
}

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
    """Enforce SiOQ packaging rules:
    - 1D tensors, norms, routers, sinks, biases, embeddings -> BF16 passthrough.
    - Routed MoE experts -> expert_tier (if cols divisible by group size).
    - Dense linear projections & lm_head -> dense_tier (if cols divisible by group size).
    """
    if len(shape) < 2 or _SENSITIVE_RE.search(name):
        return "BF16"
    cols = int(shape[-1])
    target = expert_tier if _EXPERT_RE.search(name) else dense_tier
    if target in ("Q4_g64", "Q6_g64") and (cols % 64 != 0):
        return "BF16"
    if target in ("E2M3", "MXFP8") and (cols % 32 != 0):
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


def pack_safetensors_model_to_sioq(
    input_path: Union[str, Path],
    output_dir: Union[str, Path],
    abi: str = "sm12x",
    dense_tier: Optional[str] = None,
    expert_tier: Optional[str] = None,
    shard_gib: float = 16.0,
    verify: bool = True,
    lib_path: Optional[Union[str, Path]] = None,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Stream one or more safetensors files into a page-aligned v0.7 .sioq container
    for target silicon ABI (`nax`, `sm12x`, `gfx115x`) with CRC32C verification."""
    import sioq_convert as conv

    if abi not in ABI_NAME_TO_ENUM:
        raise ValueError(f"Unsupported ABI '{abi}'. Choose from {sorted(ABI_NAME_TO_ENUM.keys())}")
    abi_enum = ABI_NAME_TO_ENUM[abi]
    def_dense, def_expert = DEFAULT_ABI_RECIPE[abi]
    d_tier = dense_tier or def_dense
    e_tier = expert_tier or def_expert
    for tname in (d_tier, e_tier):
        if tname not in SUPPORTED_TIERS:
            raise ValueError(f"Unsupported tier '{tname}'. Choose from {SUPPORTED_TIERS}")

    lib = conv.load_libsioq(lib_path)
    sf_files = _iter_safetensors_files(input_path)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    max_shard_bytes = int(shard_gib * (1024 ** 3))
    writer = ctypes.c_void_p()
    rc = lib.sioq_writer_open(
        str(out_path).encode("utf-8"),
        ctypes.c_int(SIOQ_PROFILE_L0_LOSSLESS),
        ctypes.c_uint64(max_shard_bytes),
        ctypes.byref(writer),
    )
    if rc != 0:
        raise RuntimeError(f"sioq_writer_open failed: {rc}")

    rc = lib.sioq_writer_set_layout_abi(writer, ctypes.c_int(abi_enum), ctypes.c_uint32(0))
    if rc != 0:
        lib.sioq_writer_close(writer)
        raise RuntimeError(f"sioq_writer_set_layout_abi({abi}) failed: {rc}")

    weights_hasher = hashlib.sha256()
    source_hasher = hashlib.sha256()
    tensor_summaries: List[Dict[str, Any]] = []

    try:
        for sf in sf_files:
            source_hasher.update(sf.name.encode("utf-8"))
            for name, dtype, shape, raw in _stream_safetensors_file(sf):
                source_hasher.update(name.encode("utf-8"))
                tier_name = classify_tensor_tier(name, shape, d_tier, e_tier)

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
                else:
                    vals = _raw_to_f32_list(dtype, raw)
                    if tier_name == "NVFP4":
                        data_b, scale_b, aux_b = pack_nvfp4(vals, rows, cols)
                        desc.tier = SIOQ_TIER_NATIVE_NVFP4
                        desc.scale_mode = SIOQ_SCALE_G16_E4M3_TENSOR
                        desc.rate_q4 = 18
                    elif tier_name == "E2M3":
                        data_b, scale_b = pack_fp6_e2m3(vals, rows, cols)
                        desc.tier = SIOQ_TIER_NATIVE_FP6_E2M3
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
                        desc.tier = SIOQ_TIER_NATIVE_FP8_E4M3
                        desc.scale_mode = SIOQ_SCALE_UE8M0_RAW
                        desc.rate_q4 = 33
                    else:
                        raise ValueError(f"Unhandled tier: {tier_name}")

                weights_hasher.update(name.encode("utf-8"))
                weights_hasher.update(data_b)
                weights_hasher.update(scale_b)
                weights_hasher.update(aux_b)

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
                    "data_bytes": len(data_b),
                    "scale_bytes": len(scale_b),
                    "aux_bytes": len(aux_b),
                })

        src_sha = source_hasher.digest()
        wt_sha = weights_hasher.digest()
        lib.sioq_writer_set_flags(writer, ctypes.c_uint32(SIOQ_HDR_FLAG_WEIGHTS_SHA256))
        lib.sioq_writer_set_source_sha256(writer, ctypes.c_char_p(src_sha))
        lib.sioq_writer_set_weights_sha256(writer, ctypes.c_char_p(wt_sha))
        rc = lib.sioq_writer_finalize(writer)
        if rc != 0:
            raise RuntimeError(f"sioq_writer_finalize failed: {rc}")
    finally:
        lib.sioq_writer_close(writer)

    result: Dict[str, Any] = {
        "abi": abi,
        "layout_abi": abi_enum,
        "payload_align_bytes": ABI_DEFAULT_ALIGN[abi_enum],
        "dense_tier": d_tier,
        "expert_tier": e_tier,
        "tensor_count": len(tensor_summaries),
        "tensors": tensor_summaries,
        "weights_sha256": wt_sha.hex(),
        "verified": False,
        "shard_count": 0,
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
            result["verified"] = True
            result["shard_count"] = int(lib.sioq_reader_shard_count(reader))
            result["verified_tensor_count"] = int(lib.sioq_reader_tensor_count(reader))
        finally:
            lib.sioq_reader_close(reader)

    if not quiet:
        print(
            f"[SiOQ v0.8.1] Packed {len(tensor_summaries)} tensors -> {out_path} "
            f"(abi={abi} [{abi_enum}], align={result['payload_align_bytes']} B, "
            f"dense={d_tier}, expert={e_tier}, verified={result['verified']})"
        )
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="SiOQ v0.8.1 Streaming Multi-ABI Safetensors -> .sioq Model Packer"
    )
    parser.add_argument("--input", required=True, help="Input .safetensors file or checkpoint directory")
    parser.add_argument("--output", required=True, help="Output directory for page-aligned .sioq shards")
    parser.add_argument(
        "--abi",
        choices=sorted(ABI_NAME_TO_ENUM.keys()),
        default="sm12x",
        help="Target silicon layout_abi (default: sm12x)",
    )
    parser.add_argument(
        "--dense-tier",
        choices=list(SUPPORTED_TIERS),
        default=None,
        help="Override dense/trunk/lm_head tier (defaults to ABI recipe)",
    )
    parser.add_argument(
        "--expert-tier",
        choices=list(SUPPORTED_TIERS),
        default=None,
        help="Override routed MoE expert tier (defaults to ABI recipe)",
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
        help="Optional path to libsioq shared library (defaults to build/libsioq.dylib)",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress progress summary")
    args = parser.parse_args(argv)

    tools_dir = str(Path(__file__).resolve().parent)
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)

    pack_safetensors_model_to_sioq(
        input_path=args.input,
        output_dir=args.output,
        abi=args.abi,
        dense_tier=args.dense_tier,
        expert_tier=args.expert_tier,
        shard_gib=args.shard_gib,
        verify=args.verify,
        lib_path=args.lib,
        quiet=args.quiet,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
