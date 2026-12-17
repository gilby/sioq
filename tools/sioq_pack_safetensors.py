#!/usr/bin/env python3
"""
SiOQ v0.9.3 Universal Multi-Shard Safetensors -> SIOQ0001 (.sioq) Packer.

Converts any Hugging Face / MLX / ModelOpt `.safetensors` checkpoint directory into
100% spec-compliant `SIOQ0001` v0.9.3 page-aligned `.sioq` shards plus
`model.sioq.index.json`, matching `include/sioq_format.h` and `sioq_loader.zig`
byte-for-byte.

Features:
  - Pure Python 3 standard library implementation (optional `numpy` acceleration
    and optional `libsioq` hardware CRC32C when available).
  - Exact silicon-ABI page alignment:
      * 16,384 B for Apple Silicon (`nax`, `msimd`)
      *  4,096 B for NVIDIA CUDA (`sm12x`, `sm8x`, `sm70`, `sm100`) and AMD ROCm/HIP (`gfx115x`)
  - Lossless round-trip for every tensor name (including >127 B names), every dtype
    (`BOOL`..`F8_E8M0`), and every rank (`0..5`) via an optional CRC32C-verified
    `__sioq_tensor_meta__` AUX_BLOB (`tier=25`, `aux_kind=0x10`, `required=0`).
  - Optional `--prequant-e2m3` to pre-pack MXFP8 dense/HC/lm_head projections into
    OCP FP6 E2M3 (6.25 bpw, bit-exact to `cuda/e2m3.zig::quantizeMxfp8ToTiles`).
  - Optional `--in-place-replace` for tight-disk conversions (removes a source
    `.safetensors` shard only after all of its tensors are written and CRC32C-verified).
  - Built-in `--verify` (default on) and `--self-test`.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import shutil
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    import numpy as _np  # type: ignore
except ImportError:
    _np = None

# =============================================================================
# SIOQ0001 v0.9.3 Binary Format Constants (matching include/sioq_format.h)
# =============================================================================

SIOQ_MAGIC_V8 = 0x31303030514F4953  # b"SIOQ0001" little-endian
SIOQ_VERSION_MAJOR = 9
SIOQ_VERSION_MINOR = 7
SIOQ_VERSION_STR = "0.9.7"
SIOQ_HEADER_BYTES = 256
SIOQ_DESC_BYTES = 256
SIOQ_MAX_NAME_LEN = 128
SIOQ_MAX_SHARDS = 64

SIOQ_PROFILE_L0_LOSSLESS = 0

SIOQ_HDR_FLAG_WEIGHTS_SHA256 = 1 << 20
SIOQ_HDR_FLAG_HAS_AUX_OPTIONAL = 1 << 23

SIOQ_ABI_FLAG_CDNA3_FNUZ = 1 << 0
SIOQ_ABI_FLAG_DISCRETE_STAGING = 1 << 1
SIOQ_ABI_FLAG_FP6_SPLIT_4_2 = 1 << 2
SIOQ_ABI_FLAGS_KNOWN_MASK = (
    SIOQ_ABI_FLAG_CDNA3_FNUZ | SIOQ_ABI_FLAG_DISCRETE_STAGING | SIOQ_ABI_FLAG_FP6_SPLIT_4_2
)

SIOQ_TIER_NATIVE_BF16 = 0
SIOQ_TIER_NATIVE_FP16 = 1
SIOQ_TIER_NATIVE_FP32 = 2
SIOQ_TIER_FP8_E4M3 = 3
SIOQ_TIER_NVFP4 = 5
SIOQ_TIER_FP6_E3M2 = 11
SIOQ_TIER_AFFINE_Q8_G64 = 15
SIOQ_TIER_FP6_E2M3 = 20
SIOQ_TIER_AUX_BLOB = 25

SIOQ_ACT_BF16 = 1
SIOQ_ROT_NONE = 0
SIOQ_SCALE_NONE = 0
SIOQ_SCALE_UE8M0_RAW = 2

SIOQ_META_NAME = "__sioq_tensor_meta__"
SIOQ_META_AUX_KIND = 0x10
SIOQ_META_AUX_VERSION = 1

ABI_SPECS: Dict[str, Tuple[int, int]] = {
    # abi_name: (layout_abi_enum, payload_align_bytes)
    "nax": (1, 16384),
    "msimd": (2, 16384),
    "sm12x": (3, 4096),
    "gfx115x": (4, 4096),
    "sm8x": (5, 4096),
    "sm70": (6, 4096),
    "sm100": (7, 4096),
    "sm90": (8, 4096),
    "cdna3": (9, 4096),
    "cdna4": (10, 4096),
    "rdna4": (11, 4096),
    "xe2": (12, 4096),
    "sm89": (13, 4096),
    "canonical": (16, 4096),
}

DTYPE_BYTES: Dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "F8_E8M0": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}

DTYPE_TO_TIER: Dict[str, int] = {
    "BF16": SIOQ_TIER_NATIVE_BF16,
    "F16": SIOQ_TIER_NATIVE_FP16,
    "F32": SIOQ_TIER_NATIVE_FP32,
    "F8_E4M3": SIOQ_TIER_FP8_E4M3,
}

# Struct layouts verified byte-for-byte against include/sioq_format.h and sioq_loader.zig
_HDR_STRUCT = struct.Struct("<QHHIIIIIQQQQII32s32s32sIIHHHH72s")
_DESC_STRUCT = struct.Struct("<128sIIIIIIHHIIIIQQQQQQQQI16s")
assert _HDR_STRUCT.size == SIOQ_HEADER_BYTES
assert _DESC_STRUCT.size == SIOQ_DESC_BYTES

_COPY_CHUNK = 8 * 1024 * 1024  # 8 MiB streaming copy chunk

# Metadata / config files copied to destination directory (never .safetensors/.cache/SHA256SUMS/README.md)
_COPY_EXACT = {
    "config.json",
    "configuration.json",
    "hf_quant_config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "processor_config.json",
    "image_processor_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "merges.txt",
    "vocab.json",
    "vocab.txt",
    "tiktoken.model",
    "sentencepiece.bpe.model",
    "draft_vocab.json",
    "engram-token-map.bin",
    "engram-token-map.bin.json",
}
_COPY_DIRS = {"encoding", "tokenizer-compat", "tiktoken"}
_COPY_PREFIXES = ("tokenizer", "chat_template", "LICENSE", "NOTICE")
_COPY_SUFFIXES = (".jinja", ".tiktoken")
_NEVER_COPY_EXACT = {"SHA256SUMS", "README.md", "model.safetensors.index.json", "model.sioq.index.json"}


# =============================================================================
# Reflected Castagnoli CRC32C (0x82F63B78) — Hardware libsioq or Pure Stdlib
# =============================================================================


def _build_crc32c_tables() -> Tuple[Tuple[int, ...], ...]:
    t0 = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ 0x82F63B78 if (c & 1) else (c >> 1)
        t0.append(c)
    t1 = [((t0[i] >> 8) ^ t0[t0[i] & 0xFF]) for i in range(256)]
    t2 = [((t1[i] >> 8) ^ t0[t1[i] & 0xFF]) for i in range(256)]
    t3 = [((t2[i] >> 8) ^ t0[t2[i] & 0xFF]) for i in range(256)]
    return tuple(t0), tuple(t1), tuple(t2), tuple(t3)


_CRC32C_T0, _CRC32C_T1, _CRC32C_T2, _CRC32C_T3 = _build_crc32c_tables()


def _crc32c_pure(data: bytes | bytearray | memoryview, init_crc: int = 0) -> int:
    crc = (~init_crc) & 0xFFFFFFFF
    t0, t1, t2, t3 = _CRC32C_T0, _CRC32C_T1, _CRC32C_T2, _CRC32C_T3
    mv = memoryview(data)
    n = len(mv)
    n4 = n & ~3
    i = 0
    while i < n4:
        crc ^= mv[i] | (mv[i + 1] << 8) | (mv[i + 2] << 16) | (mv[i + 3] << 24)
        crc = (
            t3[crc & 0xFF]
            ^ t2[(crc >> 8) & 0xFF]
            ^ t1[(crc >> 16) & 0xFF]
            ^ t0[(crc >> 24) & 0xFF]
        )
        i += 4
    while i < n:
        crc = (crc >> 8) ^ t0[(crc ^ mv[i]) & 0xFF]
        i += 1
    return (~crc) & 0xFFFFFFFF


def _load_fast_crc32c() -> Callable[[bytes | bytearray | memoryview, int], int]:
    # 1. Try optional google_crc32c / crc32c packages if installed.
    try:
        import crc32c as _pkg  # type: ignore

        if hasattr(_pkg, "crc32c"):
            return lambda data, init=0: int(_pkg.crc32c(data, init)) & 0xFFFFFFFF
    except Exception:
        pass
    # 2. Try libsioq shared library in sibling build/ directory or SIOQ_LIB.
    candidates: List[Path] = []
    env_lib = os.environ.get("SIOQ_LIB")
    if env_lib:
        candidates.append(Path(env_lib))
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    for name in ("libsioq.dylib", "libsioq.so"):
        candidates.append(script_dir / name)
        candidates.append(repo_root / "build" / name)
        candidates.append(repo_root / name)
    for cand in candidates:
        if not cand.is_file():
            continue
        try:
            lib = ctypes.CDLL(str(cand))
            fn = lib.sioq_crc32c
            fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
            fn.restype = ctypes.c_uint32
            # Quick sanity test against RFC 3720 check value
            probe = b"123456789"
            if fn(ctypes.c_char_p(probe), len(probe), 0) == 0xE3069283:

                def _call_lib(data: bytes | bytearray | memoryview, init: int = 0) -> int:
                    if not data:
                        return init & 0xFFFFFFFF
                    if isinstance(data, bytes):
                        return int(fn(ctypes.c_char_p(data), len(data), init & 0xFFFFFFFF))
                    buf = (ctypes.c_char * len(data)).from_buffer(data)
                    return int(fn(ctypes.byref(buf), len(data), init & 0xFFFFFFFF))

                return _call_lib
        except Exception:
            continue
    return _crc32c_pure


crc32c = _load_fast_crc32c()


def pack_fp6_split_4_2(raw_3b: bytes, rows: int, cols: int) -> bytes:
    """Bijective row-planar 4+2 split-plane FP6 transform (matches sioq_fp6_pack_split_4_2 bit-for-bit)."""
    if (cols % 4) != 0:
        raise ValueError(f"FP6 split-4-2 requires cols % 4 == 0, got {cols}")
    row_bytes = (cols // 4) * 3
    if len(raw_3b) != rows * row_bytes:
        raise ValueError(f"FP6 split-4-2 length mismatch: {len(raw_3b)} != {rows * row_bytes}")
    if _np is not None:
        arr = _np.frombuffer(raw_3b, dtype=_np.uint8).reshape(rows, cols // 4, 3).astype(_np.uint32)
        b24 = arr[:, :, 0] | (arr[:, :, 1] << 8) | (arr[:, :, 2] << 16)
        c0 = b24 & 0x3F
        c1 = (b24 >> 6) & 0x3F
        c2 = (b24 >> 12) & 0x3F
        c3 = (b24 >> 18) & 0x3F
        lo = _np.empty((rows, cols // 4, 2), dtype=_np.uint8)
        lo[:, :, 0] = (c0 & 0x0F) | ((c1 & 0x0F) << 4)
        lo[:, :, 1] = (c2 & 0x0F) | ((c3 & 0x0F) << 4)
        hi = (
            ((c0 >> 4) & 3)
            | (((c1 >> 4) & 3) << 2)
            | (((c2 >> 4) & 3) << 4)
            | (((c3 >> 4) & 3) << 6)
        ).astype(_np.uint8)
        out = _np.concatenate([lo.reshape(rows, cols // 2), hi], axis=1)
        return out.tobytes()
    out_b = bytearray(rows * row_bytes)
    lo_bytes = cols // 2
    n_grp4 = cols // 4
    for r in range(rows):
        base = r * row_bytes
        lo_base = base
        hi_base = base + lo_bytes
        for g in range(n_grp4):
            p = base + g * 3
            b24 = raw_3b[p] | (raw_3b[p + 1] << 8) | (raw_3b[p + 2] << 16)
            c0 = b24 & 0x3F
            c1 = (b24 >> 6) & 0x3F
            c2 = (b24 >> 12) & 0x3F
            c3 = (b24 >> 18) & 0x3F
            out_b[lo_base + g * 2 + 0] = (c0 & 0x0F) | ((c1 & 0x0F) << 4)
            out_b[lo_base + g * 2 + 1] = (c2 & 0x0F) | ((c3 & 0x0F) << 4)
            out_b[hi_base + g] = (
                ((c0 >> 4) & 3)
                | (((c1 >> 4) & 3) << 2)
                | (((c2 >> 4) & 3) << 4)
                | (((c3 >> 4) & 3) << 6)
            )
    return bytes(out_b)


def unpack_fp6_split_4_2(raw_split: bytes, rows: int, cols: int) -> bytes:
    """Inverse of pack_fp6_split_4_2 (matches sioq_fp6_unpack_split_4_2 bit-for-bit)."""
    if (cols % 4) != 0:
        raise ValueError(f"FP6 unpack-4-2 requires cols % 4 == 0, got {cols}")
    row_bytes = (cols // 4) * 3
    if len(raw_split) != rows * row_bytes:
        raise ValueError(f"FP6 unpack-4-2 length mismatch: {len(raw_split)} != {rows * row_bytes}")
    lo_bytes = cols // 2
    if _np is not None:
        arr = _np.frombuffer(raw_split, dtype=_np.uint8).reshape(rows, row_bytes)
        lo = arr[:, :lo_bytes].reshape(rows, cols // 4, 2).astype(_np.uint32)
        hi = arr[:, lo_bytes:].astype(_np.uint32)
        l0, l1 = lo[:, :, 0], lo[:, :, 1]
        c0 = (l0 & 0x0F) | (((hi >> 0) & 3) << 4)
        c1 = (l0 >> 4) | (((hi >> 2) & 3) << 4)
        c2 = (l1 & 0x0F) | (((hi >> 4) & 3) << 4)
        c3 = (l1 >> 4) | (((hi >> 6) & 3) << 4)
        b24 = c0 | (c1 << 6) | (c2 << 12) | (c3 << 18)
        out = _np.empty((rows, cols // 4, 3), dtype=_np.uint8)
        out[:, :, 0] = b24 & 0xFF
        out[:, :, 1] = (b24 >> 8) & 0xFF
        out[:, :, 2] = (b24 >> 16) & 0xFF
        return out.tobytes()
    out_b = bytearray(rows * row_bytes)
    n_grp4 = cols // 4
    for r in range(rows):
        base = r * row_bytes
        lo_base = base
        hi_base = base + lo_bytes
        for g in range(n_grp4):
            l0 = raw_split[lo_base + g * 2 + 0]
            l1 = raw_split[lo_base + g * 2 + 1]
            h = raw_split[hi_base + g]
            c0 = (l0 & 0x0F) | (((h >> 0) & 3) << 4)
            c1 = (l0 >> 4) | (((h >> 2) & 3) << 4)
            c2 = (l1 & 0x0F) | (((h >> 4) & 3) << 4)
            c3 = (l1 >> 4) | (((h >> 6) & 3) << 4)
            b24 = c0 | (c1 << 6) | (c2 << 12) | (c3 << 18)
            p = base + g * 3
            out_b[p + 0] = b24 & 0xFF
            out_b[p + 1] = (b24 >> 8) & 0xFF
            out_b[p + 2] = (b24 >> 16) & 0xFF
    return bytes(out_b)


# =============================================================================
# Bit-Exact OCP FP6 E2M3 Quantizer (matching zig/src/cuda/e2m3.zig)
# =============================================================================


def _build_e4m3_lut() -> Tuple[float, ...]:
    vals: List[float] = []
    for i in range(256):
        if (i & 0x7F) == 0x7F:
            vals.append(0.0)
        else:
            sgn = -1.0 if (i & 0x80) else 1.0
            e = (i >> 3) & 0xF
            m = i & 7
            v = (m / 8.0) * (2.0 ** -6) if e == 0 else (1.0 + m / 8.0) * (2.0 ** (e - 7))
            vals.append(struct.unpack("<f", struct.pack("<f", sgn * v))[0])
    return tuple(vals)


_E4M3_LUT = _build_e4m3_lut()
_E4M3_LUT_NP = _np.array(_E4M3_LUT, dtype=_np.float32) if _np is not None else None


def _ue8m0_f32(b: int) -> float:
    if b == 0:
        u = 0x00400000
    elif b == 255:
        u = 0x7FC00000
    else:
        u = (b & 0xFF) << 23
    return struct.unpack("<f", struct.pack("<I", u))[0]


def _round_half_away_nonneg(x: float) -> int:
    fl = math.floor(x)
    return fl + 1 if (x - fl) >= 0.5 else fl


def _encode_e2m3_scalar(y: float) -> int:
    # Matches zig/src/cuda/e2m3.zig::encodeE2m3 bit-for-bit.
    sign = 32 if math.copysign(1.0, y) < 0.0 else 0
    a = min(abs(y), 7.5)
    if a < 2.0:
        idx = min(_round_half_away_nonneg(a * 8.0), 16)
        return sign | idx
    elif a < 4.0:
        idx = 16 + min(_round_half_away_nonneg((a - 2.0) * 4.0), 8)
        return sign | idx
    else:
        idx = 24 + min(_round_half_away_nonneg((a - 4.0) * 2.0), 7)
        return sign | idx


def quantize_mxfp8_to_e2m3_pure(
    mxfp8_codes: bytes,
    mxfp8_scales: bytes,
    n: int,
    k: int,
) -> Tuple[bytes, bytes]:
    """Pure Python reference matching zig/src/cuda/e2m3.zig::quantizeMxfp8ToTiles."""
    if k % 64 != 0:
        raise ValueError(f"E2M3 requires k % 64 == 0, got k={k}")
    sg = k // 32
    row_bytes = (k // 4) * 3
    out_codes = bytearray(n * row_bytes)
    out_scales = bytearray(n * sg)
    inv_max = struct.unpack("<f", struct.pack("<f", 1.0 / 7.5))[0]
    lut = _E4M3_LUT
    pack_f = struct.Struct("<f").pack
    unpack_I = struct.Struct("<I").unpack

    for r in range(n):
        c_row = r * k
        s_row = r * sg
        d_row = r * row_bytes
        for b in range(sg):
            sc_in = _ue8m0_f32(mxfp8_scales[s_row + b])
            vals = [0.0] * 32
            amax = 0.0
            base = c_row + b * 32
            for j in range(32):
                v = struct.unpack("<f", pack_f(lut[mxfp8_codes[base + j]] * sc_in))[0]
                vals[j] = v
                av = abs(v)
                if av > amax:
                    amax = av
            if amax == 0.0 or not math.isfinite(amax):
                out_scales[s_row + b] = 0
                continue
            ratio = struct.unpack("<f", pack_f(amax * inv_max))[0]
            rbits = unpack_I(pack_f(ratio))[0]
            e_i32 = (rbits >> 23) & 0xFF
            if (rbits & 0x007FFFFF) != 0:
                e_i32 += 1
            e_clamped = max(1, min(254, e_i32))
            inv_sc = _ue8m0_f32(254 - e_clamped)
            out_scales[s_row + b] = e_clamped
            c_off = d_row + b * 24
            for g in range(8):
                c0 = _encode_e2m3_scalar(struct.unpack("<f", pack_f(vals[4 * g + 0] * inv_sc))[0])
                c1 = _encode_e2m3_scalar(struct.unpack("<f", pack_f(vals[4 * g + 1] * inv_sc))[0])
                c2 = _encode_e2m3_scalar(struct.unpack("<f", pack_f(vals[4 * g + 2] * inv_sc))[0])
                c3 = _encode_e2m3_scalar(struct.unpack("<f", pack_f(vals[4 * g + 3] * inv_sc))[0])
                bits24 = c0 | (c1 << 6) | (c2 << 12) | (c3 << 18)
                out_codes[c_off + 3 * g + 0] = bits24 & 0xFF
                out_codes[c_off + 3 * g + 1] = (bits24 >> 8) & 0xFF
                out_codes[c_off + 3 * g + 2] = (bits24 >> 16) & 0xFF
    return bytes(out_codes), bytes(out_scales)


def quantize_mxfp8_to_e2m3(
    mxfp8_codes: bytes,
    mxfp8_scales: bytes,
    n: int,
    k: int,
) -> Tuple[bytes, bytes]:
    """Vectorized float32 bit-exact MXFP8 -> SiOQ row-major FP6 E2M3 quantizer."""
    if _np is None:
        return quantize_mxfp8_to_e2m3_pure(mxfp8_codes, mxfp8_scales, n, k)
    np = _np
    if k % 64 != 0:
        raise ValueError(f"E2M3 requires k % 64 == 0, got k={k}")
    sg = k // 32
    row_bytes = (k // 4) * 3
    out_codes = bytearray(n * row_bytes)
    out_scales = bytearray(n * sg)

    inv_max = np.float32(1.0 / 7.5)
    c_arr = np.frombuffer(mxfp8_codes, dtype=np.uint8).reshape(n, sg, 32)
    s_arr = np.frombuffer(mxfp8_scales, dtype=np.uint8).reshape(n, sg)

    # Process in row strips to keep peak RAM bounded (<64 MiB even for 248k-row lm_head).
    strip = max(1, min(n, (4 * 1024 * 1024) // max(1, k)))
    for r0 in range(0, n, strip):
        r1 = min(n, r0 + strip)
        c_blk = c_arr[r0:r1]
        s_blk = s_arr[r0:r1]

        # UE8M0 decode -> f32 matching ue8m0f
        s_u32 = s_blk.astype(np.uint32) << np.uint32(23)
        s_u32 = np.where(s_blk == 0, np.uint32(0x00400000), s_u32)
        s_u32 = np.where(s_blk == 255, np.uint32(0x7FC00000), s_u32)
        sc_in = s_u32.view(np.float32)[..., None]

        vals = _E4M3_LUT_NP[c_blk] * sc_in  # float32 [rows, sg, 32]
        amax = np.max(np.abs(vals), axis=2)  # float32 [rows, sg]
        bad = (amax == np.float32(0.0)) | (~np.isfinite(amax))

        ratio = amax * inv_max
        rbits = ratio.view(np.uint32)
        e_i32 = ((rbits >> np.uint32(23)) & np.uint32(0xFF)).astype(np.int32)
        e_i32 += ((rbits & np.uint32(0x007FFFFF)) != 0).astype(np.int32)
        e_clamped = np.clip(e_i32, 1, 254).astype(np.uint8)
        e_dst = np.where(bad, np.uint8(0), e_clamped)

        inv_e = (254 - e_clamped.astype(np.int32)).astype(np.uint32)
        inv_u32 = np.where(inv_e == 0, np.uint32(0x00400000), inv_e << np.uint32(23))
        inv_sc = inv_u32.view(np.float32)[..., None]

        y = vals * inv_sc
        # Extract IEEE sign bit (including -0.0) matching std.math.signbit
        sign = ((y.view(np.uint32) >> np.uint32(31)) << np.uint32(5)).astype(np.uint8)
        a = np.minimum(np.abs(y), np.float32(7.5))

        # Exact round-half-away-from-zero matching Zig @round
        x0 = a * np.float32(8.0)
        f0 = np.floor(x0)
        q0 = np.minimum(f0 + (x0 - f0 >= np.float32(0.5)), np.float32(16.0)).astype(np.uint8)

        x1 = (a - np.float32(2.0)) * np.float32(4.0)
        f1 = np.floor(x1)
        q1 = (16 + np.minimum(f1 + (x1 - f1 >= np.float32(0.5)), np.float32(8.0)).astype(np.uint8)).astype(np.uint8)

        x2 = (a - np.float32(4.0)) * np.float32(2.0)
        f2 = np.floor(x2)
        q2 = (24 + np.minimum(f2 + (x2 - f2 >= np.float32(0.5)), np.float32(7.0)).astype(np.uint8)).astype(np.uint8)

        idx = np.where(a < np.float32(2.0), q0, np.where(a < np.float32(4.0), q1, q2))
        codes6 = np.where(bad[..., None], np.uint8(0), (sign | idx)).astype(np.uint32)

        # Pack 4 consecutive 6-bit codes into 3 bytes LE
        c4 = codes6.reshape(r1 - r0, k // 4, 4)
        bits24 = c4[:, :, 0] | (c4[:, :, 1] << 6) | (c4[:, :, 2] << 12) | (c4[:, :, 3] << 18)
        packed = np.empty((r1 - r0, k // 4, 3), dtype=np.uint8)
        packed[:, :, 0] = (bits24 & 0xFF).astype(np.uint8)
        packed[:, :, 1] = ((bits24 >> 8) & 0xFF).astype(np.uint8)
        packed[:, :, 2] = ((bits24 >> 16) & 0xFF).astype(np.uint8)

        out_codes[r0 * row_bytes : r1 * row_bytes] = packed.tobytes()
        out_scales[r0 * sg : r1 * sg] = e_dst.tobytes()

    return bytes(out_codes), bytes(out_scales)


# =============================================================================
# Container Helpers
# =============================================================================


def align_up(v: int, align: int) -> int:
    return (v + align - 1) & ~(align - 1)


def pack_header(
    *,
    shard_index: int,
    shard_count: int,
    tensor_count: int,
    max_shard_bytes: int,
    tensor_table_offset: int,
    payload_offset: int,
    payload_bytes: int,
    flags: int,
    source_sha256: bytes,
    weights_sha256: bytes,
    layout_abi: int,
    payload_align_bytes: int,
    abi_flags: int = 0,
) -> bytes:
    raw_zero = _HDR_STRUCT.pack(
        SIOQ_MAGIC_V8,
        SIOQ_VERSION_MAJOR,
        SIOQ_VERSION_MINOR,
        SIOQ_HEADER_BYTES,
        SIOQ_PROFILE_L0_LOSSLESS,
        shard_index,
        shard_count,
        tensor_count,
        max_shard_bytes,
        tensor_table_offset,
        payload_offset,
        payload_bytes,
        flags,
        0,  # header_crc32 zeroed for checksum
        source_sha256.ljust(32, b"\x00")[:32],
        weights_sha256.ljust(32, b"\x00")[:32],
        b"\x00" * 32,
        layout_abi,
        payload_align_bytes,
        0,
        0,
        0,
        abi_flags & 0xFFFF,
        b"\x00" * 72,
    )
    crc = crc32c(raw_zero, 0)
    return raw_zero[:68] + struct.pack("<I", crc) + raw_zero[72:]


def pack_desc(
    *,
    name: str,
    shard_index: int,
    tier: int,
    scale_mode: int,
    rate_q4: int,
    rows: int,
    cols: int,
    data_offset: int,
    data_bytes: int,
    payload_crc32: int,
    reserved: bytes = b"\x00" * 16,
) -> bytes:
    name_b = name.encode("utf-8")[: SIOQ_MAX_NAME_LEN - 1]
    name_padded = name_b + b"\x00" * (SIOQ_MAX_NAME_LEN - len(name_b))
    return _DESC_STRUCT.pack(
        name_padded,
        shard_index,
        tier,
        SIOQ_ACT_BF16,
        SIOQ_ROT_NONE,
        scale_mode,
        0,  # codebook
        rate_q4,
        0,  # state_bits
        min(rows, 0xFFFFFFFF),
        min(cols, 0xFFFFFFFF),
        1,  # num_experts
        1,  # split_k_groups
        data_offset if data_bytes > 0 else 0,
        data_bytes,
        0,
        0,  # scale_offset, scale_bytes
        0,
        0,  # aux_offset, aux_bytes
        0,
        0,  # rot_seed_left, rot_seed_right
        payload_crc32 & 0xFFFFFFFF,
        reserved.ljust(16, b"\x00")[:16],
    )


def _tensor_dims(shape: Sequence[int]) -> Tuple[int, int]:
    if not shape:
        return 1, 1
    if len(shape) == 1:
        return 1, int(shape[0])
    rows = 1
    for d in shape[:-1]:
        rows *= int(d)
    return rows, int(shape[-1])


# =============================================================================
# Source Safetensors Inspection & Sharding Plan
# =============================================================================


class SourceTensor:
    __slots__ = (
        "name",
        "dtype",
        "shape",
        "src_path",
        "src_offset",
        "src_nbytes",
        "src_fp6_split_4_2",
        "out_dtype",
        "out_shape",
        "out_nbytes",
        "tier",
        "scale_mode",
        "rate_q4",
        "e2m3_scale_tensor",
        "e2m3_weight_tensor",
    )

    def __init__(
        self,
        name: str,
        dtype: str,
        shape: List[int],
        src_path: Path,
        src_offset: int,
        src_nbytes: int,
        src_fp6_split_4_2: bool = False,
    ) -> None:
        self.name = name
        self.dtype = dtype
        self.shape = shape
        self.src_path = src_path
        self.src_offset = src_offset
        self.src_nbytes = src_nbytes
        self.src_fp6_split_4_2 = src_fp6_split_4_2
        self.out_dtype = dtype
        self.out_shape = list(shape)
        self.out_nbytes = src_nbytes
        self.tier = DTYPE_TO_TIER.get(dtype, SIOQ_TIER_NATIVE_BF16)
        self.scale_mode = SIOQ_SCALE_NONE
        self.rate_q4 = 0
        self.e2m3_scale_tensor: Optional["SourceTensor"] = None
        self.e2m3_weight_tensor: Optional["SourceTensor"] = None


def _read_safetensors_header(sf_path: Path) -> Tuple[Dict[str, Any], int, int]:
    """Read header from either a `.safetensors` shard or a `__sioq_tensor_meta__` `.sioq` shard.
    Returns `(header_dict, data_base_offset, src_abi_flags)`."""
    file_size = sf_path.stat().st_size
    if file_size < 8:
        raise ValueError(f"Truncated shard file: {sf_path}")
    with open(sf_path, "rb") as f:
        prefix = f.read(8)
        if struct.unpack("<Q", prefix)[0] == SIOQ_MAGIC_V8:
            if file_size < SIOQ_HEADER_BYTES:
                raise ValueError(f"Truncated SIOQ header: {sf_path}")
            f.seek(0)
            raw_hdr = f.read(SIOQ_HEADER_BYTES)
            fields = _HDR_STRUCT.unpack(raw_hdr)
            tensor_cnt = fields[7]
            table_off = fields[9]
            src_abi_flags = fields[22]
            f.seek(table_off)
            table = f.read(tensor_cnt * SIOQ_DESC_BYTES)
            meta_off = meta_len = 0
            for i in range(tensor_cnt):
                d = _DESC_STRUCT.unpack(table[i * SIOQ_DESC_BYTES : (i + 1) * SIOQ_DESC_BYTES])
                dname = d[0].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
                if d[2] == SIOQ_TIER_AUX_BLOB and dname == SIOQ_META_NAME:
                    meta_off, meta_len = d[13], d[14]
                    break
            if meta_len == 0:
                raise ValueError(f"Source .sioq shard missing __sioq_tensor_meta__: {sf_path}")
            f.seek(meta_off)
            hdr = json.loads(f.read(meta_len).decode("utf-8"))
            return hdr, 0, src_abi_flags
        hdr_len = struct.unpack("<Q", prefix)[0]
        if hdr_len > file_size - 8 or hdr_len > 100_000_000:
            raise ValueError(f"Invalid safetensors header length {hdr_len} in {sf_path}")
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    return hdr, 8 + hdr_len, 0


def _discover_source_shards(
    input_dir: Path,
    exclude_files: Sequence[str],
) -> Tuple[List[Path], Optional[Dict[str, str]]]:
    excl = set(exclude_files)
    for idx_name in ("model.safetensors.index.json", "model.sioq.index.json"):
        idx_path = input_dir / idx_name
        if idx_path.is_file():
            doc = json.loads(idx_path.read_text(encoding="utf-8"))
            wm = doc.get("weight_map")
            if isinstance(wm, dict) and wm:
                weight_map = {str(k): str(v) for k, v in wm.items()}
                seen: Set[str] = set()
                shards: List[Path] = []
                for rel in sorted(set(weight_map.values())):
                    if rel in excl or Path(rel).name in excl:
                        continue
                    if rel not in seen:
                        seen.add(rel)
                        p = input_dir / rel
                        if not p.is_file():
                            raise FileNotFoundError(f"Indexed shard missing: {p}")
                        shards.append(p)
                if shards:
                    return shards, weight_map

    shards = []
    for pattern in ("*.safetensors", "*.sioq"):
        for p in sorted(input_dir.glob(pattern)):
            if p.name in excl:
                continue
            shards.append(p)
        if shards:
            return shards, None
    raise FileNotFoundError(f"No .safetensors or .sioq files found in {input_dir}")


def _scan_source_tensors(
    input_dir: Path,
    skip_prefixes: Sequence[str],
    skip_substrs: Sequence[str],
    exclude_files: Sequence[str],
    prequant_e2m3: bool,
) -> Tuple[List[SourceTensor], Dict[str, Any]]:
    shard_paths, weight_map = _discover_source_shards(input_dir, exclude_files)
    tensors: List[SourceTensor] = []
    by_name: Dict[str, SourceTensor] = {}
    src_meta: Dict[str, Any] = {}

    for sp in shard_paths:
        rel_str = sp.relative_to(input_dir).as_posix()
        hdr, data_start, src_abi_flags = _read_safetensors_header(sp)
        src_is_split = (src_abi_flags & SIOQ_ABI_FLAG_FP6_SPLIT_4_2) != 0
        if isinstance(hdr.get("__metadata__"), dict):
            for k, v in hdr["__metadata__"].items():
                src_meta.setdefault(str(k), str(v))
        for name, info in hdr.items():
            if name == "__metadata__":
                continue
            if weight_map is not None:
                listed = weight_map.get(name)
                if listed is not None and listed != rel_str:
                    continue
            if any(name.startswith(pref) for pref in skip_prefixes):
                continue
            if any(sub in name for sub in skip_substrs):
                continue
            if name in by_name:
                raise ValueError(f"Duplicate tensor {name} in {sp}")
            dtype = str(info["dtype"])
            shape = [int(d) for d in info["shape"]]
            off0, off1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            if off1 < off0:
                raise ValueError(f"Invalid data_offsets for {name} in {sp}")
            st_obj = SourceTensor(
                name=name,
                dtype=dtype,
                shape=shape,
                src_path=sp,
                src_offset=data_start + off0,
                src_nbytes=off1 - off0,
                src_fp6_split_4_2=src_is_split,
            )
            tensors.append(st_obj)
            by_name[name] = st_obj

    # Detect existing pre-packed FP6 E2M3 tensors (e.g. when upgrading a v0.9.3 .sioq pack to v0.9.6 split 4+2)
    existing_e2m3 = 0
    for t in tensors:
        if t.name.endswith(".weight") and t.dtype == "U8" and len(t.shape) == 2 and t.shape[0] > 0 and t.shape[1] > 0:
            scale_name = t.name[: -len(".weight")] + ".weight_scale"
            sc = by_name.get(scale_name)
            if (
                sc is not None
                and sc.dtype in ("U8", "F8_E8M0")
                and len(sc.shape) == 2
                and sc.shape[0] == t.shape[0]
                and sc.shape[1] > 0
                and t.shape[1] == sc.shape[1] * 24
            ):
                t.tier = SIOQ_TIER_FP6_E2M3
                t.scale_mode = SIOQ_SCALE_UE8M0_RAW
                t.rate_q4 = 25
                existing_e2m3 += 1
    if existing_e2m3 > 0:
        src_meta["sioq_e2m3_tensors"] = str(existing_e2m3)

    if prequant_e2m3:
        e2m3_count = 0
        for t in tensors:
            if not t.name.endswith(".weight"):
                continue
            if t.dtype != "F8_E4M3" or len(t.shape) != 2:
                continue
            if ".ple_embedding." in t.name or ".mlp.experts." in t.name:
                continue
            n, k = t.shape[0], t.shape[1]
            if n <= 0 or k <= 0 or (k % 64) != 0:
                continue
            scale_name = t.name[: -len(".weight")] + ".weight_scale"
            sc = by_name.get(scale_name)
            if sc is None or sc.dtype not in ("U8", "F8_E8M0") or sc.shape != [n, k // 32]:
                continue
            # Mark pair for bit-exact E2M3 pre-quantization
            t.out_dtype = "U8"
            t.out_shape = [n, (k // 4) * 3]
            t.out_nbytes = n * ((k // 4) * 3)
            t.tier = SIOQ_TIER_FP6_E2M3
            t.scale_mode = SIOQ_SCALE_UE8M0_RAW
            t.rate_q4 = 25
            t.e2m3_scale_tensor = sc
            sc.e2m3_weight_tensor = t
            sc.out_dtype = "U8"
            e2m3_count += 1
        src_meta["sioq_prequant_e2m3_tensors"] = str(e2m3_count)

    return tensors, src_meta


def _should_copy_aux_file(path: Path) -> bool:
    name = path.name
    if name in _NEVER_COPY_EXACT or name.endswith(".safetensors") or name.endswith(".sioq"):
        return False
    if name.startswith("."):
        return False
    if name in _COPY_EXACT:
        return True
    if any(name.startswith(p) for p in _COPY_PREFIXES):
        return True
    if any(name.endswith(s) for s in _COPY_SUFFIXES):
        return True
    return False


def copy_checkpoint_metadata(input_dir: Path, output_dir: Path) -> List[str]:
    copied: List[str] = []
    if input_dir.resolve() == output_dir.resolve():
        return copied
    for item in sorted(input_dir.iterdir()):
        if item.is_dir() and item.name in _COPY_DIRS:
            dst_sub = output_dir / item.name
            if dst_sub.exists():
                shutil.rmtree(dst_sub)
            shutil.copytree(item, dst_sub)
            copied.append(item.name + "/")
            continue
        if not item.is_file() or item.is_symlink():
            if item.is_symlink() and item.is_file() and _should_copy_aux_file(item):
                shutil.copy2(item, output_dir / item.name, follow_symlinks=True)
                copied.append(item.name)
            continue
        if _should_copy_aux_file(item):
            shutil.copy2(item, output_dir / item.name)
            copied.append(item.name)
    return copied


# =============================================================================
# Shard Partitioning, Streaming Writer & Verifier
# =============================================================================


def _partition_tensors_into_shards(
    tensors: Sequence[SourceTensor],
    max_shard_bytes: int,
    align: int,
) -> List[List[SourceTensor]]:
    """Group tensors into shards <= max_shard_bytes, keeping E2M3 weight+scale pairs together."""
    shards: List[List[SourceTensor]] = []
    cur: List[SourceTensor] = []
    # Reserve generous headroom for header + descriptor table + JSON metadata
    cur_bytes = align * 2
    emitted: Set[str] = set()

    for t in tensors:
        if t.name in emitted:
            continue
        group: List[SourceTensor] = [t]
        if t.e2m3_scale_tensor is not None and t.e2m3_scale_tensor.name not in emitted:
            group.append(t.e2m3_scale_tensor)
        elif t.e2m3_weight_tensor is not None and t.e2m3_weight_tensor.name not in emitted:
            group = [t.e2m3_weight_tensor, t]

        group_bytes = sum(align_up(g.out_nbytes, align) + SIOQ_DESC_BYTES + 160 for g in group)
        if cur and (cur_bytes + group_bytes) > max_shard_bytes:
            shards.append(cur)
            cur = []
            cur_bytes = align * 2
        cur.extend(group)
        for g in group:
            emitted.add(g.name)
        cur_bytes += group_bytes

    if cur:
        shards.append(cur)
    if not shards:
        raise ValueError("No tensors left to pack after filtering")
    return shards


def _build_shard_layout(
    shard_tensors: Sequence[SourceTensor],
    align: int,
    shard_meta: Dict[str, str],
) -> Tuple[int, bytes, List[int], int]:
    """Compute exact aligned offsets and __sioq_tensor_meta__ JSON for one shard."""
    desc_count = 1 + len(shard_tensors)
    payload_offset = align_up(SIOQ_HEADER_BYTES + desc_count * SIOQ_DESC_BYTES, align)

    meta_alloc = align
    while True:
        cursor = align_up(payload_offset + meta_alloc, align)
        offsets: List[int] = []
        meta_obj: Dict[str, Any] = {"__metadata__": shard_meta}
        for t in shard_tensors:
            off = cursor
            end = off + t.out_nbytes
            offsets.append(off)
            meta_obj[t.name] = {
                "dtype": t.out_dtype,
                "shape": t.out_shape,
                "data_offsets": [off, end],
            }
            cursor = align_up(end, align)
        meta_json = json.dumps(meta_obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        if len(meta_json) <= meta_alloc:
            return payload_offset, meta_json, offsets, cursor
        meta_alloc = align_up(len(meta_json), align)


def _write_one_shard(
    out_path: Path,
    shard_tensors: Sequence[SourceTensor],
    shard_index: int,
    shard_count: int,
    abi_enum: int,
    align: int,
    max_shard_bytes: int,
    source_sha256: bytes,
    shard_meta: Dict[str, str],
    fp6_split_4_2: bool = False,
) -> Tuple[bytes, int]:
    """Stream-write one SIOQ0001 shard atomically; returns (weights_sha256_bytes, file_bytes)."""
    payload_offset, meta_json, offsets, total_size = _build_shard_layout(shard_tensors, align, shard_meta)
    desc_count = 1 + len(shard_tensors)
    tmp_path = out_path.with_suffix(".sioq.tmp")

    # Cache E2M3 quantization results across (weight, scale) pair within this shard
    e2m3_scale_cache: Dict[str, bytes] = {}
    weights_hasher = hashlib.sha256()
    descs: List[bytes] = []

    # Descriptor 0: __sioq_tensor_meta__ optional AUX_BLOB
    meta_crc = crc32c(meta_json, 0)
    meta_reserved = bytearray(16)
    meta_reserved[8] = SIOQ_META_AUX_KIND
    meta_reserved[9] = SIOQ_META_AUX_VERSION
    meta_reserved[10] = 0  # optional
    descs.append(
        pack_desc(
            name=SIOQ_META_NAME,
            shard_index=shard_index,
            tier=SIOQ_TIER_AUX_BLOB,
            scale_mode=SIOQ_SCALE_NONE,
            rate_q4=0,
            rows=1,
            cols=len(meta_json),
            data_offset=payload_offset,
            data_bytes=len(meta_json),
            payload_crc32=meta_crc,
            reserved=bytes(meta_reserved),
        )
    )

    open_srcs: Dict[Path, Any] = {}
    try:
        with open(tmp_path, "wb") as out_f:
            # Reserve header + descriptor table + padding up to payload_offset
            out_f.write(b"\x00" * payload_offset)
            # Write __sioq_tensor_meta__ at payload_offset
            out_f.write(meta_json)
            pos = payload_offset + len(meta_json)

            for t, off in zip(shard_tensors, offsets):
                if off > pos:
                    out_f.write(b"\x00" * (off - pos))
                    pos = off
                assert pos == off

                weights_hasher.update(t.name.encode("utf-8"))
                t_crc = 0

                if t.e2m3_scale_tensor is not None:
                    # Quantize MXFP8 weight + scale -> SiOQ row-major E2M3 + UE8M0
                    sc = t.e2m3_scale_tensor
                    wf = open_srcs.get(t.src_path)
                    if wf is None:
                        wf = open(t.src_path, "rb")
                        open_srcs[t.src_path] = wf
                    wf.seek(t.src_offset)
                    raw_w = wf.read(t.src_nbytes)
                    if len(raw_w) != t.src_nbytes:
                        raise IOError(f"Short read for {t.name} in {t.src_path}")

                    sf = open_srcs.get(sc.src_path)
                    if sf is None:
                        sf = open(sc.src_path, "rb")
                        open_srcs[sc.src_path] = sf
                    sf.seek(sc.src_offset)
                    raw_s = sf.read(sc.src_nbytes)
                    if len(raw_s) != sc.src_nbytes:
                        raise IOError(f"Short read for {sc.name} in {sc.src_path}")

                    e2_codes, e2_scales = quantize_mxfp8_to_e2m3(raw_w, raw_s, t.shape[0], t.shape[1])
                    if fp6_split_4_2:
                        e2_codes = pack_fp6_split_4_2(e2_codes, t.shape[0], t.shape[1])
                    assert len(e2_codes) == t.out_nbytes and len(e2_scales) == sc.out_nbytes
                    e2m3_scale_cache[sc.name] = e2_scales
                    out_f.write(e2_codes)
                    pos += len(e2_codes)
                    t_crc = crc32c(e2_codes, 0)
                    weights_hasher.update(e2_codes)
                    rows, cols = t.shape[0], t.shape[1]
                elif t.tier == SIOQ_TIER_FP6_E2M3 and (fp6_split_4_2 != t.src_fp6_split_4_2):
                    # Convert existing FP6_E2M3 payload between canonical 3B/4 and v0.9.6 split 4+2
                    sf = open_srcs.get(t.src_path)
                    if sf is None:
                        sf = open(t.src_path, "rb")
                        open_srcs[t.src_path] = sf
                    sf.seek(t.src_offset)
                    raw_fp6 = sf.read(t.src_nbytes)
                    if len(raw_fp6) != t.src_nbytes:
                        raise IOError(f"Short read for {t.name} in {t.src_path}")
                    n_rows = t.out_shape[0]
                    k_cols = (t.out_shape[1] // 3) * 4
                    conv = (
                        pack_fp6_split_4_2(raw_fp6, n_rows, k_cols)
                        if fp6_split_4_2
                        else unpack_fp6_split_4_2(raw_fp6, n_rows, k_cols)
                    )
                    out_f.write(conv)
                    pos += len(conv)
                    t_crc = crc32c(conv, 0)
                    weights_hasher.update(conv)
                    rows, cols = n_rows, k_cols
                elif t.name in e2m3_scale_cache:
                    e2_scales = e2m3_scale_cache.pop(t.name)
                    out_f.write(e2_scales)
                    pos += len(e2_scales)
                    t_crc = crc32c(e2_scales, 0)
                    weights_hasher.update(e2_scales)
                    rows, cols = _tensor_dims(t.out_shape)
                else:
                    # Stream raw tensor bytes in 8 MiB chunks (O(1) RAM)
                    sf = open_srcs.get(t.src_path)
                    if sf is None:
                        sf = open(t.src_path, "rb")
                        open_srcs[t.src_path] = sf
                    sf.seek(t.src_offset)
                    remaining = t.src_nbytes
                    while remaining > 0:
                        chunk = sf.read(min(_COPY_CHUNK, remaining))
                        if not chunk:
                            raise IOError(f"Short read for {t.name} in {t.src_path}")
                        out_f.write(chunk)
                        pos += len(chunk)
                        remaining -= len(chunk)
                        t_crc = crc32c(chunk, t_crc)
                        weights_hasher.update(chunk)
                    rows, cols = _tensor_dims(t.out_shape)

                descs.append(
                    pack_desc(
                        name=t.name,
                        shard_index=shard_index,
                        tier=t.tier,
                        scale_mode=t.scale_mode,
                        rate_q4=t.rate_q4,
                        rows=rows,
                        cols=cols,
                        data_offset=off,
                        data_bytes=t.out_nbytes,
                        payload_crc32=t_crc,
                    )
                )

            # Pad final shard length to exact page alignment
            if total_size > pos:
                out_f.write(b"\x00" * (total_size - pos))
                pos = total_size
            assert pos == total_size

            wt_sha = weights_hasher.digest()
            hdr_abi_flags = SIOQ_ABI_FLAG_FP6_SPLIT_4_2 if fp6_split_4_2 else 0
            hdr = pack_header(
                shard_index=shard_index,
                shard_count=shard_count,
                tensor_count=desc_count,
                max_shard_bytes=max_shard_bytes,
                tensor_table_offset=SIOQ_HEADER_BYTES,
                payload_offset=payload_offset,
                payload_bytes=total_size - payload_offset,
                flags=SIOQ_HDR_FLAG_WEIGHTS_SHA256 | SIOQ_HDR_FLAG_HAS_AUX_OPTIONAL,
                source_sha256=source_sha256,
                weights_sha256=wt_sha,
                layout_abi=abi_enum,
                payload_align_bytes=align,
                abi_flags=hdr_abi_flags,
            )
            out_f.seek(0)
            out_f.write(hdr)
            for d in descs:
                out_f.write(d)
            out_f.flush()
            os.fsync(out_f.fileno())
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    finally:
        for f in open_srcs.values():
            f.close()

    os.replace(tmp_path, out_path)
    return wt_sha, total_size


def verify_sioq_shard(shard_path: Path, expected_align: Optional[int] = None) -> Dict[str, Any]:
    """Validate SIOQ0001 magic, header CRC32C, descriptor table, alignment, __sioq_tensor_meta__, and streaming CRC32C."""
    file_size = shard_path.stat().st_size
    if file_size < SIOQ_HEADER_BYTES:
        raise ValueError(f"{shard_path}: file smaller than 256-byte SIOQ header")

    with open(shard_path, "rb") as f:
        raw_hdr = f.read(SIOQ_HEADER_BYTES)
        fields = _HDR_STRUCT.unpack(raw_hdr)
        (
            magic,
            ver_maj,
            ver_min,
            hdr_bytes,
            _profile,
            shard_idx,
            shard_cnt,
            tensor_cnt,
            _max_shard,
            table_off,
            payload_off,
            payload_bytes,
            _flags,
            stored_hdr_crc,
            _src_sha,
            wt_sha,
            _draft_sha,
            layout_abi,
            align_bytes,
            _tile_m,
            _tile_n,
            _tile_k,
            abi_flags,
            _reserved,
        ) = fields

        if magic != SIOQ_MAGIC_V8:
            raise ValueError(f"{shard_path}: bad magic 0x{magic:016x}")
        if ver_maj not in (8, 9) or ver_min != SIOQ_VERSION_MINOR:
            raise ValueError(f"{shard_path}: unexpected version {ver_maj}.{ver_min}")
        if (abi_flags & ~SIOQ_ABI_FLAGS_KNOWN_MASK) != 0:
            raise ValueError(f"{shard_path}: unknown abi_flags 0x{abi_flags:04x}")
        if hdr_bytes != SIOQ_HEADER_BYTES:
            raise ValueError(f"{shard_path}: unexpected header_bytes {hdr_bytes}")
        zeroed = raw_hdr[:68] + b"\x00\x00\x00\x00" + raw_hdr[72:]
        calc_hdr_crc = crc32c(zeroed, 0)
        if calc_hdr_crc != stored_hdr_crc:
            raise ValueError(
                f"{shard_path}: header CRC32C mismatch (stored=0x{stored_hdr_crc:08x}, calc=0x{calc_hdr_crc:08x})"
            )
        if expected_align is not None and align_bytes != expected_align:
            raise ValueError(f"{shard_path}: alignment {align_bytes} != expected {expected_align}")
        if align_bytes not in (64, 4096, 16384):
            raise ValueError(f"{shard_path}: invalid alignment {align_bytes}")
        if shard_cnt == 0 or shard_cnt > SIOQ_MAX_SHARDS or shard_idx >= shard_cnt:
            raise ValueError(f"{shard_path}: invalid shard_index {shard_idx}/{shard_cnt}")
        table_len = tensor_cnt * SIOQ_DESC_BYTES
        if table_off < SIOQ_HEADER_BYTES or table_off + table_len > file_size:
            raise ValueError(f"{shard_path}: descriptor table out of bounds")
        if payload_off + payload_bytes > file_size:
            raise ValueError(f"{shard_path}: payload bounds exceed file size")

        f.seek(table_off)
        table_raw = f.read(table_len)
        meta_desc = None
        for i in range(tensor_cnt):
            d_raw = table_raw[i * SIOQ_DESC_BYTES : (i + 1) * SIOQ_DESC_BYTES]
            d = _DESC_STRUCT.unpack(d_raw)
            name = d[0].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
            tier = d[2]
            d_off, d_bytes = d[13], d[14]
            stored_crc = d[21]
            reserved = d[22]
            if d_bytes > 0:
                if (d_off & (align_bytes - 1)) != 0:
                    raise ValueError(f"{shard_path}: tensor {name} offset {d_off} not {align_bytes}-byte aligned")
                if d_off + d_bytes > file_size:
                    raise ValueError(f"{shard_path}: tensor {name} range [{d_off}, {d_off + d_bytes}) out of bounds")
            # Streaming CRC32C check
            f.seek(d_off)
            rem = d_bytes
            calc_crc = 0
            while rem > 0:
                buf = f.read(min(_COPY_CHUNK, rem))
                if not buf:
                    raise ValueError(f"{shard_path}: short read verifying {name}")
                calc_crc = crc32c(buf, calc_crc)
                rem -= len(buf)
            if calc_crc != stored_crc:
                raise ValueError(
                    f"{shard_path}: payload CRC32C mismatch for {name} "
                    f"(stored=0x{stored_crc:08x}, calc=0x{calc_crc:08x})"
                )
            if tier == SIOQ_TIER_AUX_BLOB and name == SIOQ_META_NAME and reserved[8] == SIOQ_META_AUX_KIND:
                if reserved[10] != 0:
                    raise ValueError(f"{shard_path}: __sioq_tensor_meta__ must be optional (required=0)")
                meta_desc = (d_off, d_bytes)

        if meta_desc is None:
            raise ValueError(f"{shard_path}: missing __sioq_tensor_meta__ AUX_BLOB")

        f.seek(meta_desc[0])
        meta_obj = json.loads(f.read(meta_desc[1]).decode("utf-8"))
        ranges: List[Tuple[int, int, str]] = []
        for tname, info in meta_obj.items():
            if tname == "__metadata__":
                continue
            dtype = info["dtype"]
            shape = info["shape"]
            b0, b1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            n_el = 1
            for dim in shape:
                n_el *= int(dim)
            expected_bytes = n_el * DTYPE_BYTES[dtype]
            if b1 < b0 or (b1 - b0) != expected_bytes or b1 > file_size:
                raise ValueError(f"{shard_path}: invalid meta range for {tname}")
            if b1 > b0:
                if b0 < payload_off or (b0 & (align_bytes - 1)) != 0:
                    raise ValueError(f"{shard_path}: unaligned/low meta offset {b0} for {tname}")
                if b0 < meta_desc[0] + meta_desc[1] and meta_desc[0] < b1:
                    raise ValueError(f"{shard_path}: tensor {tname} overlaps __sioq_tensor_meta__")
                ranges.append((b0, b1, tname))

        ranges.sort()
        for prev, curr in zip(ranges, ranges[1:]):
            if curr[0] < prev[1]:
                raise ValueError(f"{shard_path}: overlapping tensors {prev[2]} and {curr[2]}")

    return {
        "shard_index": shard_idx,
        "shard_count": shard_cnt,
        "layout_abi": layout_abi,
        "abi_flags": abi_flags,
        "payload_align_bytes": align_bytes,
        "tensor_count": len(ranges),
        "file_bytes": file_size,
        "weights_sha256": wt_sha.hex(),
    }


def pack_checkpoint(
    input_dir: Path,
    output_dir: Path,
    *,
    abi: str,
    shard_gib: float = 15.5,
    start_shard: int = 0,
    skip_prefixes: Sequence[str] = (),
    skip_substrs: Sequence[str] = (),
    exclude_files: Sequence[str] = (),
    prequant_e2m3: bool = False,
    fp6_split_4_2: bool = False,
    in_place_replace: bool = False,
    verify: bool = True,
    quiet: bool = False,
) -> Dict[str, Any]:
    if abi not in ABI_SPECS:
        raise ValueError(f"Unsupported ABI '{abi}'. Choose from {sorted(ABI_SPECS.keys())}")
    if shard_gib <= 0.0 or shard_gib > 16.0:
        raise ValueError(f"--shard-gib must be in (0, 16.0], got {shard_gib}")
    if start_shard < 0:
        raise ValueError(f"--start-shard must be >= 0, got {start_shard}")

    abi_enum, align = ABI_SPECS[abi]
    max_shard_bytes = int(shard_gib * (1024 ** 3))
    output_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    tensors, src_meta = _scan_source_tensors(input_dir, skip_prefixes, skip_substrs, exclude_files, prequant_e2m3)
    shard_groups = _partition_tensors_into_shards(tensors, max_shard_bytes, align)
    shard_count = start_shard + len(shard_groups)
    if shard_count > SIOQ_MAX_SHARDS:
        raise ValueError(
            f"Checkpoint requires {shard_count} shards (start_shard={start_shard} + {len(shard_groups)}), "
            f"exceeding SIOQ_MAX_SHARDS={SIOQ_MAX_SHARDS}; raise --shard-gib"
        )

    # Track which source files still have tensors remaining in future output shards (for --in-place-replace)
    last_shard_for_src: Dict[Path, int] = {}
    for gi, grp in enumerate(shard_groups):
        for t in grp:
            last_shard_for_src[t.src_path] = gi
            if t.e2m3_scale_tensor is not None:
                last_shard_for_src[t.e2m3_scale_tensor.src_path] = max(
                    last_shard_for_src.get(t.e2m3_scale_tensor.src_path, -1), gi
                )

    source_hasher = hashlib.sha256()
    for t in tensors:
        source_hasher.update(t.name.encode("utf-8"))
        source_hasher.update(t.dtype.encode("utf-8"))
    source_sha256 = source_hasher.digest()

    copied_aux = copy_checkpoint_metadata(input_dir, output_dir)

    weight_map: Dict[str, str] = {}
    global_weights_hasher = hashlib.sha256()
    total_payload_bytes = 0
    total_file_bytes = 0
    shard_reports: List[Dict[str, Any]] = []
    removed_sources: List[str] = []

    for gi, grp in enumerate(shard_groups):
        shard_idx = start_shard + gi
        shard_name = f"model-{shard_idx:05d}.sioq"
        shard_path = output_dir / shard_name
        shard_meta = dict(src_meta)
        shard_meta.update(
            {
                "format": "sioq",
                "version": SIOQ_VERSION_STR,
                "layout_abi": abi,
                "payload_align_bytes": str(align),
                "fp6_split_4_2": "true" if fp6_split_4_2 else "false",
            }
        )
        wt_sha, fbytes = _write_one_shard(
            shard_path,
            grp,
            shard_idx,
            shard_count,
            abi_enum,
            align,
            max_shard_bytes,
            source_sha256,
            shard_meta,
            fp6_split_4_2=fp6_split_4_2,
        )
        global_weights_hasher.update(wt_sha)
        total_file_bytes += fbytes
        for t in grp:
            weight_map[t.name] = shard_name
            total_payload_bytes += t.out_nbytes

        if verify or in_place_replace:
            vinfo = verify_sioq_shard(shard_path, expected_align=align)
            shard_reports.append({"file": shard_name, **vinfo})
        else:
            shard_reports.append({"file": shard_name, "shard_index": shard_idx, "file_bytes": fbytes})

        if not quiet:
            print(
                f"[sioq-pack] wrote {shard_name} ({fbytes / (1024 ** 3):.2f} GiB, "
                f"{len(grp)} tensors, align={align} B"
                f"{', verified' if (verify or in_place_replace) else ''})",
                flush=True,
            )

        if in_place_replace:
            for src_path, last_gi in list(last_shard_for_src.items()):
                if last_gi == gi and src_path.exists():
                    src_path.unlink()
                    removed_sources.append(src_path.name)
                    del last_shard_for_src[src_path]

    global_wt_hex = global_weights_hasher.hexdigest()
    index_doc = {
        "metadata": {
            "format": "sioq",
            "version": SIOQ_VERSION_STR,
            "layout_abi": abi_enum,
            "abi_name": abi,
            "payload_align_bytes": align,
            "weights_sha256": global_wt_hex,
            "total_size": total_payload_bytes,
            "prequant_e2m3": prequant_e2m3,
            "fp6_split_4_2": fp6_split_4_2,
        },
        "weight_map": weight_map,
    }
    index_path = output_dir / "model.sioq.index.json"
    tmp_index = output_dir / "model.sioq.index.json.tmp"
    tmp_index.write_text(json.dumps(index_doc, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    os.replace(tmp_index, index_path)

    elapsed = time.monotonic() - t0
    if not quiet:
        print(
            f"[sioq-pack] done: {len(shard_groups)} shard(s), {len(weight_map)} tensors, "
            f"{total_file_bytes / (1024 ** 3):.2f} GiB in {elapsed:.1f} s "
            f"(weights_sha256={global_wt_hex[:16]}...)",
            flush=True,
        )

    return {
        "abi": abi,
        "layout_abi": abi_enum,
        "payload_align_bytes": align,
        "shards": shard_reports,
        "tensor_count": len(weight_map),
        "total_payload_bytes": total_payload_bytes,
        "total_file_bytes": total_file_bytes,
        "weights_sha256": global_wt_hex,
        "copied_aux": copied_aux,
        "removed_sources": removed_sources,
        "elapsed_s": elapsed,
    }


# =============================================================================
# Built-In Self-Test
# =============================================================================


def _write_test_safetensors(path: Path, tensors: Dict[str, Tuple[str, List[int], bytes]]) -> None:
    hdr: Dict[str, Any] = {"__metadata__": {"format": "pt"}}
    cursor = 0
    chunks: List[bytes] = []
    for name, (dtype, shape, raw) in tensors.items():
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [cursor, cursor + len(raw)]}
        cursor += len(raw)
        chunks.append(raw)
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)


def _read_sioq_tensor_bytes(shard_path: Path, name: str) -> Tuple[str, List[int], bytes, int]:
    with open(shard_path, "rb") as f:
        raw_hdr = f.read(SIOQ_HEADER_BYTES)
        fields = _HDR_STRUCT.unpack(raw_hdr)
        tensor_cnt = fields[7]
        table_off = fields[9]
        f.seek(table_off)
        table = f.read(tensor_cnt * SIOQ_DESC_BYTES)
        meta_off = meta_len = 0
        for i in range(tensor_cnt):
            d = _DESC_STRUCT.unpack(table[i * SIOQ_DESC_BYTES : (i + 1) * SIOQ_DESC_BYTES])
            dname = d[0].split(b"\x00", 1)[0].decode("utf-8")
            if d[2] == SIOQ_TIER_AUX_BLOB and dname == SIOQ_META_NAME:
                meta_off, meta_len = d[13], d[14]
                break
        f.seek(meta_off)
        meta = json.loads(f.read(meta_len).decode("utf-8"))
        info = meta[name]
        b0, b1 = info["data_offsets"]
        f.seek(b0)
        return info["dtype"], info["shape"], f.read(b1 - b0), b0


def run_self_test() -> int:
    # 1. RFC 3720 Castagnoli CRC32C check value (both pure and active backend)
    assert _crc32c_pure(b"123456789", 0) == 0xE3069283, "pure CRC32C vector mismatch"
    assert crc32c(b"123456789", 0) == 0xE3069283, "active CRC32C vector mismatch"

    # 2. Verify numpy vs pure-Python E2M3 quantizer bit-exactness
    n_test, k_test = 6, 128
    mxfp8_w = bytes([(i * 37 + 11) & 0xFF for i in range(n_test * k_test)])
    mxfp8_s = bytes([124 + (i % 7) for i in range(n_test * (k_test // 32))])
    pure_c, pure_s = quantize_mxfp8_to_e2m3_pure(mxfp8_w, mxfp8_s, n_test, k_test)
    fast_c, fast_s = quantize_mxfp8_to_e2m3(mxfp8_w, mxfp8_s, n_test, k_test)
    assert pure_c == fast_c and pure_s == fast_s, "numpy E2M3 quantizer diverged from pure reference"

    with tempfile.TemporaryDirectory(prefix="sioq_pack_selftest_") as td:
        root = Path(td)
        src = root / "src"
        src.mkdir()
        (src / "config.json").write_text('{"model_type":"selftest"}\n', encoding="utf-8")
        (src / "tokenizer.json").write_text("{}\n", encoding="utf-8")
        (src / "README.md").write_text("should not be copied\n", encoding="utf-8")
        (src / "SHA256SUMS").write_text("should not be copied\n", encoding="utf-8")

        long_name = (
            "model.language_model.layers.0."
            "very_long_namespace_exceeding_128_bytes_to_prove_aux_meta_roundtrip."
            "self_attn.q_proj.weight_suffix_1234567890"
        )
        assert len(long_name.encode("utf-8")) > SIOQ_MAX_NAME_LEN

        shard1_tensors = {
            long_name: ("BF16", [4, 8], bytes([(i * 13 + 3) & 0xFF for i in range(4 * 8 * 2)])),
            "model.f16_1d": ("F16", [16], bytes([(i * 7 + 1) & 0xFF for i in range(16 * 2)])),
            "model.u32_3d": ("U32", [2, 3, 4], bytes([(i * 19 + 5) & 0xFF for i in range(2 * 3 * 4 * 4)])),
            "model.vision_4d": ("U8", [2, 3, 4, 5], bytes([(i * 23 + 7) & 0xFF for i in range(2 * 3 * 4 * 5)])),
            "skip.me.weight": ("BF16", [4], b"\x00" * 8),
        }
        shard2_tensors = {
            "model.layers.0.linear.weight": ("F8_E4M3", [n_test, k_test], mxfp8_w),
            "model.layers.0.linear.weight_scale": ("F8_E8M0", [n_test, k_test // 32], mxfp8_s),
            "model.scalar_f32": ("F32", [], struct.pack("<f", 3.25)),
        }
        _write_test_safetensors(src / "model-00001-of-00002.safetensors", shard1_tensors)
        _write_test_safetensors(src / "model-00002-of-00002.safetensors", shard2_tensors)
        wm = {k: "model-00001-of-00002.safetensors" for k in shard1_tensors}
        wm.update({k: "model-00002-of-00002.safetensors" for k in shard2_tensors})
        (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}), encoding="utf-8")

        # 3. Lossless nax (16 KiB aligned) with --skip-prefix
        out_nax = root / "out_nax"
        res_nax = pack_checkpoint(
            src,
            out_nax,
            abi="nax",
            shard_gib=0.0001,  # force multi-shard!
            skip_prefixes=["skip."],
            verify=True,
            quiet=True,
        )
        assert res_nax["payload_align_bytes"] == 16384
        assert len(res_nax["shards"]) >= 2
        assert (out_nax / "config.json").is_file()
        assert (out_nax / "tokenizer.json").is_file()
        assert not (out_nax / "README.md").exists()
        assert not (out_nax / "SHA256SUMS").exists()
        idx_nax = json.loads((out_nax / "model.sioq.index.json").read_text(encoding="utf-8"))
        assert "skip.me.weight" not in idx_nax["weight_map"]

        expected_all = {**shard1_tensors, **shard2_tensors}
        expected_all.pop("skip.me.weight")
        for tname, (edtype, eshape, eraw) in expected_all.items():
            sname = idx_nax["weight_map"][tname]
            gdtype, gshape, graw, goff = _read_sioq_tensor_bytes(out_nax / sname, tname)
            assert gdtype == edtype and gshape == eshape and graw == eraw, f"roundtrip mismatch on {tname}"
            assert (goff % 16384) == 0, f"offset {goff} not 16 KiB aligned"

        # 4. sm12x (4 KiB aligned) with --start-shard 1 and --prequant-e2m3
        out_sm12x = root / "out_sm12x"
        res_sm = pack_checkpoint(
            src,
            out_sm12x,
            abi="sm12x",
            start_shard=1,
            skip_prefixes=["skip."],
            prequant_e2m3=True,
            verify=True,
            quiet=True,
        )
        assert res_sm["payload_align_bytes"] == 4096
        assert res_sm["shards"][0]["file"] == "model-00001.sioq"
        idx_sm = json.loads((out_sm12x / "model.sioq.index.json").read_text(encoding="utf-8"))
        e2_shard = out_sm12x / idx_sm["weight_map"]["model.layers.0.linear.weight"]
        gdtype, gshape, graw, goff = _read_sioq_tensor_bytes(e2_shard, "model.layers.0.linear.weight")
        assert gdtype == "U8" and gshape == [n_test, (k_test // 4) * 3] and graw == pure_c
        assert (goff % 4096) == 0
        sdtype, sshape, sraw, _ = _read_sioq_tensor_bytes(e2_shard, "model.layers.0.linear.weight_scale")
        assert sdtype == "U8" and sshape == [n_test, k_test // 32] and sraw == pure_s

        # 4b. sm12x v0.9.6 --fp6-split-4-2 + .sioq -> .sioq round-trip (split <-> canonical)
        out_split = root / "out_sm12x_split"
        res_split = pack_checkpoint(
            out_sm12x,
            out_split,
            abi="sm12x",
            fp6_split_4_2=True,
            verify=True,
            quiet=True,
        )
        assert res_split["shards"][0]["abi_flags"] == SIOQ_ABI_FLAG_FP6_SPLIT_4_2
        idx_sp = json.loads((out_split / "model.sioq.index.json").read_text(encoding="utf-8"))
        sp_shard = out_split / idx_sp["weight_map"]["model.layers.0.linear.weight"]
        _, _, sp_raw, _ = _read_sioq_tensor_bytes(sp_shard, "model.layers.0.linear.weight")
        assert sp_raw == pack_fp6_split_4_2(pure_c, n_test, k_test)
        assert unpack_fp6_split_4_2(sp_raw, n_test, k_test) == pure_c

        out_back = root / "out_sm70_canonical"
        res_back = pack_checkpoint(
            out_split,
            out_back,
            abi="sm70",
            fp6_split_4_2=False,
            verify=True,
            quiet=True,
        )
        assert res_back["shards"][0]["abi_flags"] == 0
        idx_bk = json.loads((out_back / "model.sioq.index.json").read_text(encoding="utf-8"))
        bk_shard = out_back / idx_bk["weight_map"]["model.layers.0.linear.weight"]
        _, _, bk_raw, _ = _read_sioq_tensor_bytes(bk_shard, "model.layers.0.linear.weight")
        assert bk_raw == pure_c

        # 5. Corruption detection (header CRC and payload CRC must fail closed)
        corrupt = out_sm12x / "corrupt.sioq"
        raw_bytes = bytearray(e2_shard.read_bytes())
        raw_bytes[68] ^= 0xFF
        corrupt.write_bytes(raw_bytes)
        try:
            verify_sioq_shard(corrupt)
            raise AssertionError("corrupt header CRC was not rejected")
        except ValueError:
            pass

        raw_bytes = bytearray(e2_shard.read_bytes())
        raw_bytes[goff] ^= 0x01
        corrupt.write_bytes(raw_bytes)
        try:
            verify_sioq_shard(corrupt)
            raise AssertionError("corrupt payload CRC was not rejected")
        except ValueError:
            pass

        # 6. --in-place-replace test on a working copy
        work = root / "work"
        shutil.copytree(src, work)
        res_ip = pack_checkpoint(
            work,
            work,
            abi="gfx115x",
            in_place_replace=True,
            verify=True,
            quiet=True,
        )
        assert len(res_ip["removed_sources"]) == 2
        assert not list(work.glob("*.safetensors"))
        assert (work / "model.sioq.index.json").is_file()

    print(
        f"[sioq-pack] self-test PASSED "
        f"(numpy={'yes' if _np is not None else 'no'}, "
        f"crc32c={'fast' if crc32c is not _crc32c_pure else 'stdlib'})"
    )
    return 0


# =============================================================================
# CLI
# =============================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Universal multi-shard .safetensors -> SIOQ0001 (.sioq) packer (v0.9.3)."
    )
    p.add_argument("--input", type=Path, help="Source .safetensors checkpoint directory")
    p.add_argument("--output", type=Path, help="Destination .sioq checkpoint directory")
    p.add_argument(
        "--abi",
        choices=sorted(ABI_SPECS.keys()),
        default="sm12x",
        help="Target silicon layout ABI (sets layout_abi and page alignment: 16 KiB for nax/msimd, 4 KiB otherwise)",
    )
    p.add_argument(
        "--shard-gib",
        type=float,
        default=15.5,
        help="Maximum bytes per output .sioq shard in GiB (default: 15.5, max: 16.0)",
    )
    p.add_argument(
        "--start-shard",
        type=int,
        default=0,
        help="Starting shard index (default: 0; e.g., 1 when model-00000.sioq holds a separate trunk)",
    )
    p.add_argument(
        "--skip-prefix",
        action="append",
        default=[],
        help="Skip tensors whose names start with PREFIX (repeatable)",
    )
    p.add_argument(
        "--skip-substr",
        action="append",
        default=[],
        help="Skip tensors whose names contain SUBSTR (repeatable)",
    )
    p.add_argument(
        "--exclude-file",
        action="append",
        default=[],
        help="Exclude source .safetensors file by name or relative path (repeatable)",
    )
    p.add_argument(
        "--prequant-e2m3",
        action="store_true",
        help="Pre-quantize MXFP8 dense/HC/lm_head projections into SiOQ row-major OCP FP6 E2M3 (bit-exact to CUDA e2m3.zig)",
    )
    p.add_argument(
        "--fp6-split-4-2",
        action="store_true",
        help="Emit v0.9.6 row-planar split 4+2 FP6 E2M3 payload and set SIOQ_ABI_FLAG_FP6_SPLIT_4_2 (for sm12x)",
    )
    p.add_argument(
        "--in-place-replace",
        action="store_true",
        help="Remove each converted source .safetensors shard immediately after its .sioq shard is CRC32C-verified",
    )
    p.add_argument(
        "--verify",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Re-open and CRC32C-verify every written .sioq shard (default: on)",
    )
    p.add_argument("--quiet", action="store_true", help="Suppress per-shard progress logs")
    p.add_argument("--self-test", action="store_true", help="Run built-in multi-shard round-trip and CRC32C self-test")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test()
    if args.input is None or args.output is None:
        parser.error("--input and --output are required unless --self-test is given")
    pack_checkpoint(
        args.input,
        args.output,
        abi=args.abi,
        shard_gib=args.shard_gib,
        start_shard=args.start_shard,
        skip_prefixes=args.skip_prefix,
        skip_substrs=args.skip_substr,
        exclude_files=args.exclude_file,
        prequant_e2m3=args.prequant_e2m3,
        fp6_split_4_2=args.fp6_split_4_2,
        in_place_replace=args.in_place_replace,
        verify=args.verify,
        quiet=args.quiet,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
