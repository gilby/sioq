#!/usr/bin/env python3
"""
SIOQ v0.5 Streaming & GPU-Accelerated `safetensors -> .sioq` Multi-Shard Converter CLI.

Supports:
  - Generic streaming safetensors -> .sioq conversion (pure Python fallback for tests,
    auto-accelerated via `build/libsioq_gpu.dylib` on Apple Silicon).
  - First-class production hybrid conversion modes emitting exact tensor names
    expected by BOTH `TensorFold-sioq` and `mlx-serve-sioq`:
      * `--mode glm53-hybrid` : GLM-5.3-Flash MLX affine switch_mlp (4/5/6/8-bit, g64)
                                -> P1 3.00b / 4.00b ring128 or open_seg `.sioq`
      * `--mode dsv41-l0`     : DeepSeek-V4.1-Flash native MXFP4 + lossless UE8M0 Top-3
                                popcount packing + row-tANS Engram sidecars/tensors
      * `--mode dsv41-p1`     : DeepSeek-V4.1-Flash MXFP4 -> P1 3.00b GPU Viterbi
                                experts while keeping MTP layers lossless L0
  - Optional `--calib-hessian PATH` (.npz) for router-weighted Hessian LDL/GPTQ
    quantization via `libsioq.dylib:sioq_hessian_quantize_matrix`.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import platform
import re
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple, Union

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]


# =============================================================================
# 1. SIOQ v0.6 Constants & Ctypes Bindings (matching include/sioq_*.h, v0.5 compat)
# =============================================================================

SIOQ_PROFILE_L0_LOSSLESS = 0
SIOQ_PROFILE_P1_TRELLIS = 1
SIOQ_PROFILE_P2_FAST_PROMPT = 2
SIOQ_PROFILE_P3_INT8_EXACT = 3
SIOQ_PROFILE_P1_MIXED_V6 = 4

SIOQ_HDR_FLAG_ZERO_ULP = 1 << 0
SIOQ_HDR_FLAG_K64_ASC = 1 << 1
SIOQ_HDR_FLAG_PER_EXPERT_TIER = 1 << 2
SIOQ_HDR_FLAG_PAIR_MAJOR = 1 << 3
# Bit 4 unassigned (reusable)
SIOQ_HDR_FLAG_I8_HEAD = 1 << 5
SIOQ_HDR_FLAG_DRAFT_FP4 = 1 << 6
SIOQ_HDR_FLAG_WOA_MXFP8_EXACT = 1 << 7
SIOQ_HDR_FLAG_EP_IN_TP = 1 << 8
SIOQ_HDR_FLAG_LAYER_MAJOR_HESSIAN = 1 << 9
# Bit 10 unassigned (reusable)
SIOQ_HDR_FLAG_FUSED_SV_FWHT = 1 << 11
SIOQ_HDR_FLAG_HOT_COLD_SPLIT = 1 << 12
SIOQ_HDR_FLAG_FP4_HEAD = 1 << 13
SIOQ_HDR_FLAG_A8_PREFILL = 1 << 14
SIOQ_HDR_FLAG_INLINE_NON_EXPERT = 1 << 15
SIOQ_HDR_FLAG_L0_HOT_CLUSTERED = 1 << 16
# Bits 17, 18 unassigned (reusable)
SIOQ_HDR_FLAG_WIDE_FWHT = 1 << 19
SIOQ_HDR_FLAG_WEIGHTS_SHA256 = 1 << 20
SIOQ_HDR_FLAG_HAS_KV_PROFILE = 1 << 21
SIOQ_HDR_FLAG_HAS_AUX_REQUIRED = 1 << 22
SIOQ_HDR_FLAG_HAS_AUX_OPTIONAL = 1 << 23
SIOQ_HDR_FLAG_CANONICAL = 1 << 24
SIOQ_HDR_FLAG_HOT_COMPANION = 1 << 25
SIOQ_STATE_BITS_DEFAULT_V61 = 16

SIOQ_TFLAG_CLASS_B_A16_DECODE = 1 << 0
SIOQ_TFLAG_MSE_CLIPPED = 1 << 1
SIOQ_TFLAG_SHARED_MOE_SEED = 1 << 2
SIOQ_TFLAG_CURVETQ_NOROT = 1 << 3
SIOQ_TFLAG_SINQ_NORM = 1 << 4
SIOQ_TFLAG_ROW_CONTIG_RING = 1 << 5

SIOQ_TIER_NATIVE_BF16 = 0
SIOQ_TIER_NATIVE_FP16 = 1
SIOQ_TIER_NATIVE_FP32 = 2
SIOQ_TIER_FP8_E4M3 = 3
SIOQ_TIER_MXFP4 = 4
SIOQ_TIER_NVFP4 = 5
SIOQ_TIER_TRELLIS_I8 = 6
SIOQ_TIER_PRQ_I8 = 7
SIOQ_TIER_PRQ_FP4 = 8
SIOQ_TIER_ENGRAM_TANS_FP8 = 9
SIOQ_TIER_L0_BF16_TOP3 = 10
SIOQ_TIER_FP6_E3M2 = 11
SIOQ_TIER_I8_HEAD = 12
SIOQ_TIER_DRAFT_MXFP4 = 13
SIOQ_TIER_MIXED_EXPERT_BANK = 14
SIOQ_TIER_AFFINE_Q8_G64 = 15
SIOQ_TIER_FP4_HEAD = 16
SIOQ_TIER_HI8 = 17
SIOQ_TIER_HSQ4 = 18
SIOQ_TIER_SLAB_TRELLIS_I8 = 19
SIOQ_TIER_FP6_E2M3 = 20
SIOQ_TIER_AFFINE_Q4_G64 = 21
SIOQ_TIER_AFFINE_Q6_G64 = 22
SIOQ_TIER_HI6 = 23
SIOQ_TIER_HI4 = 24
SIOQ_TIER_AUX_BLOB = 25

SIOQ_AUX_SUBTYPE_NONE = 0
SIOQ_AUX_SUBTYPE_DRAFT_VOCAB_MAP = 1
SIOQ_AUX_SUBTYPE_PLE_TABLE = 2
SIOQ_AUX_SUBTYPE_EXPERT_SENSITIVITY = 3
SIOQ_AUX_SUBTYPE_KV_CHANNEL_MEAN = 4
SIOQ_AUX_FLAG_REQUIRED = 1 << 0

SIOQ_PLE_ENC_BF16 = 0
SIOQ_PLE_ENC_FP16 = 1
SIOQ_PLE_ENC_NF4_ROW = 2
SIOQ_PLE_ENC_I8_ROW = 3
SIOQ_PLE_MAGIC = 0x31454C50514F4953  # "SIOQPLE1" LE
SIOQ_PLE_HEADER_VERSION = 1

SIOQ_KV_MEAN_MAGIC = 0x314E4D564B514953  # "SIQKVMN1" LE
SIOQ_KV_MEAN_HEADER_VERSION = 1
SIOQ_KV_MEAN_DTYPE_FP16 = 1
SIOQ_KV_MEAN_DTYPE_FP32 = 2
SIOQ_KV_MEAN_FLAG_HAS_MU_K = 1 << 0
SIOQ_KV_MEAN_FLAG_HAS_MU_V = 1 << 1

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
SIOQ_SCALE_UE8M0_TOP3_PACK = 3
SIOQ_SCALE_L0_TOP3_EXP = 4
SIOQ_SCALE_G32_FP16_I8HEAD = 5
SIOQ_SCALE_G32_FP16_FP4HEAD = 6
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

SIOQ_EXPERT_FLAG_HOT_CONTIG = 1 << 3

SIOQ_CB_NONE = 0
SIOQ_CB_CPT_I8 = 1
SIOQ_CB_CPT_FP8 = 2
# 3..7 unassigned
SIOQ_CB_POP25 = 8

SIOQ_INT8_K_MAX = 131008
SIOQ_OK = 0

RATE_BPW_TO_Q4: Dict[float, int] = {
    0.75: 3,
    1.00: 4,
    1.25: 5,
    1.50: 6,
    1.75: 7,
    2.00: 8,
    2.25: 9,
    2.50: 10,
    2.75: 11,
    3.00: 12,
    3.25: 13,
    3.50: 14,
    4.00: 16,
    5.00: 20,
}

PROFILE_NAME_TO_ENUM: Dict[str, int] = {
    "L0": SIOQ_PROFILE_L0_LOSSLESS,
    "P1": SIOQ_PROFILE_P1_TRELLIS,
    "P2": SIOQ_PROFILE_P2_FAST_PROMPT,
    "P3": SIOQ_PROFILE_P3_INT8_EXACT,
    "P1_MIXED": SIOQ_PROFILE_P1_MIXED_V6,
}

CODEBOOK_NAME_TO_ENUM: Dict[str, int] = {
    "none": SIOQ_CB_NONE,
    "cpt_i8": SIOQ_CB_CPT_I8,
    "cpt_fp8": SIOQ_CB_CPT_FP8,
    "pop25": SIOQ_CB_POP25,
}


class SioqExpertTierEntry(ctypes.Structure):
    _layout_ = "ms"
    _pack_ = 1
    _fields_ = [
        ("expert_id", ctypes.c_uint32),
        ("sub_tier", ctypes.c_uint16),
        ("rate_q4", ctypes.c_uint16),
        ("codebook", ctypes.c_uint16),
        ("flags", ctypes.c_uint16),
        ("data_bytes", ctypes.c_uint32),
        ("data_rel_off", ctypes.c_uint64),
        ("scale_rel_off", ctypes.c_uint32),
        ("scale_bytes", ctypes.c_uint32),
    ]


assert ctypes.sizeof(SioqExpertTierEntry) == 32, f"Expected 32B expert entry, got {ctypes.sizeof(SioqExpertTierEntry)}"


class SioqSlabDesc(ctypes.Structure):
    _layout_ = "ms"
    _pack_ = 1
    _fields_ = [
        ("rate_q4", ctypes.c_uint16),
        ("codebook", ctypes.c_uint16),
        ("data_bytes", ctypes.c_uint32),
        ("data_rel_off", ctypes.c_uint64),
    ]


assert ctypes.sizeof(SioqSlabDesc) == 16, f"Expected 16B slab desc, got {ctypes.sizeof(SioqSlabDesc)}"


def sioq_ple_row_bytes(enc: int, row_dim: int) -> int:
    if row_dim <= 0:
        return 0
    if enc in (SIOQ_PLE_ENC_BF16, SIOQ_PLE_ENC_FP16):
        return 0 if row_dim > (0xFFFFFFFF // 2) else row_dim * 2
    if enc == SIOQ_PLE_ENC_NF4_ROW:
        return 0 if (row_dim & 1) != 0 else (2 + (row_dim >> 1))
    if enc == SIOQ_PLE_ENC_I8_ROW:
        return 0 if row_dim > (0xFFFFFFFF - 2) else (2 + row_dim)
    return 0


def _py_crc32c(data: bytes, init_crc: int = 0) -> int:
    crc = (~init_crc) & 0xFFFFFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            mask = -(crc & 1) & 0xFFFFFFFF
            crc = (crc >> 1) ^ (0x82F63B78 & mask)
    return (~crc) & 0xFFFFFFFF


def _f32_to_bf16_rne(x: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    if (u & 0x7FFFFFFF) > 0x7F800000:
        return ((u >> 16) | 0x0040) & 0xFFFF
    lsb = (u >> 16) & 1
    u = (u + 0x7FFF + lsb) & 0xFFFFFFFF
    return (u >> 16) & 0xFFFF


def _bf16_to_f32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (b & 0xFFFF) << 16))[0]


def ple_i8_encode_row(row_f32: Sequence[float]) -> bytes:
    """Encode a 1D float row into SIOQ_PLE_ENC_I8_ROW (2 + dim bytes: LE BF16 absmax + int8 [-127..127])."""
    dim = len(row_f32)
    if dim == 0:
        raise ValueError("row_f32 must be non-empty")
    amax = 0.0
    vals: List[float] = []
    for v in row_f32:
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError("ple_i8_encode_row rejects non-finite input")
        vals.append(fv)
        av = abs(fv)
        if av > amax:
            amax = av
    scale_bf16 = _f32_to_bf16_rne(amax) if amax > 0.0 else 0
    if (scale_bf16 & 0x7F80) == 0x7F80:
        raise OverflowError("BF16 scale overflow")
    scale_f32 = _bf16_to_f32(scale_bf16)
    inv_step = (127.0 / scale_f32) if scale_f32 > 0.0 else 0.0
    out = bytearray(2 + dim)
    struct.pack_into("<H", out, 0, scale_bf16)
    for i, fv in enumerate(vals):
        if inv_step > 0.0:
            q = int(round(fv * inv_step))
            q = -127 if q < -127 else (127 if q > 127 else q)
        else:
            q = 0
        out[2 + i] = q & 0xFF
    return bytes(out)


def ple_i8_decode_row(enc_row: bytes, row_dim: int) -> List[float]:
    """Decode a SIOQ_PLE_ENC_I8_ROW record back to float32 values; rejects NaN/Inf BF16 scales fail-closed."""
    if row_dim <= 0 or len(enc_row) < 2 + row_dim:
        raise ValueError("Invalid SIOQ_PLE_ENC_I8_ROW buffer length")
    scale_bf16 = struct.unpack_from("<H", enc_row, 0)[0]
    if (scale_bf16 & 0x7F80) == 0x7F80:
        raise ValueError("SIOQ_PLE_ENC_I8_ROW scale is NaN or Inf")
    step = _bf16_to_f32(scale_bf16) / 127.0
    return [step * struct.unpack_from("<b", enc_row, 2 + i)[0] for i in range(row_dim)]


def pack_kv_channel_mean_blob(
    dtype: int,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    mu_k: Optional[bytes] = None,
    mu_v: Optional[bytes] = None,
) -> bytes:
    """Pack a CRC32C-sealed SIQKVMN1 optional AUX_BLOB (SIOQ_AUX_SUBTYPE_KV_CHANNEL_MEAN = 4)."""
    if dtype == SIOQ_KV_MEAN_DTYPE_FP16:
        elem_b = 2
    elif dtype == SIOQ_KV_MEAN_DTYPE_FP32:
        elem_b = 4
    else:
        raise ValueError(f"Unsupported KV mean dtype: {dtype}")
    if num_layers <= 0 or num_kv_heads <= 0 or head_dim <= 0 or (mu_k is None and mu_v is None):
        raise ValueError("Invalid KV channel mean geometry or empty vectors")
    one_b = num_layers * num_kv_heads * head_dim * elem_b
    flags = 0
    chunks: List[bytes] = []
    if mu_k is not None:
        if len(mu_k) != one_b:
            raise ValueError("mu_k byte length mismatch")
        flags |= SIOQ_KV_MEAN_FLAG_HAS_MU_K
        chunks.append(mu_k)
    if mu_v is not None:
        if len(mu_v) != one_b:
            raise ValueError("mu_v byte length mismatch")
        flags |= SIOQ_KV_MEAN_FLAG_HAS_MU_V
        chunks.append(mu_v)
    payload = b"".join(chunks)
    if dtype == SIOQ_KV_MEAN_DTYPE_FP16:
        for off in range(0, len(payload), 2):
            h = struct.unpack_from("<H", payload, off)[0]
            if (h & 0x7C00) == 0x7C00:
                raise ValueError("Non-finite FP16 value in KV channel mean payload")
    else:
        for off in range(0, len(payload), 4):
            u = struct.unpack_from("<I", payload, off)[0]
            if (u & 0x7F800000) == 0x7F800000:
                raise ValueError("Non-finite FP32 value in KV channel mean payload")
    payload_crc = _py_crc32c(payload, 0)
    hdr0 = struct.pack(
        "<QIIIIIIQII16s",
        SIOQ_KV_MEAN_MAGIC,
        SIOQ_KV_MEAN_HEADER_VERSION,
        dtype,
        num_layers,
        num_kv_heads,
        head_dim,
        flags,
        64,
        payload_crc,
        0,
        b"\x00" * 16,
    )
    hdr_crc = _py_crc32c(hdr0, 0)
    hdr = struct.pack(
        "<QIIIIIIQII16s",
        SIOQ_KV_MEAN_MAGIC,
        SIOQ_KV_MEAN_HEADER_VERSION,
        dtype,
        num_layers,
        num_kv_heads,
        head_dim,
        flags,
        64,
        payload_crc,
        hdr_crc,
        b"\x00" * 16,
    )
    return hdr + payload


def validate_kv_channel_mean_blob(blob: bytes) -> Dict[str, int]:
    """Fail-closed validator for SIQKVMN1 AUX_BLOB payloads; returns parsed header fields."""
    if len(blob) < 64:
        raise ValueError("Truncated SIQKVMN1 header")
    (
        magic, version, dtype, num_layers, num_kv_heads, head_dim,
        flags, data_offset, payload_crc, header_crc, _res,
    ) = struct.unpack_from("<QIIIIIIQII16s", blob, 0)
    if magic != SIOQ_KV_MEAN_MAGIC or version != SIOQ_KV_MEAN_HEADER_VERSION:
        raise ValueError("Bad SIQKVMN1 magic or version")
    zeroed = bytearray(blob[:64])
    struct.pack_into("<I", zeroed, 44, 0)
    if _py_crc32c(bytes(zeroed), 0) != header_crc:
        raise ValueError("SIQKVMN1 header CRC32C mismatch")
    if dtype == SIOQ_KV_MEAN_DTYPE_FP16:
        elem_b = 2
    elif dtype == SIOQ_KV_MEAN_DTYPE_FP32:
        elem_b = 4
    else:
        raise ValueError("Unsupported SIQKVMN1 dtype")
    known_flags = SIOQ_KV_MEAN_FLAG_HAS_MU_K | SIOQ_KV_MEAN_FLAG_HAS_MU_V
    if num_layers == 0 or num_kv_heads == 0 or head_dim == 0 or (flags & ~known_flags) != 0 or (flags & known_flags) == 0:
        raise ValueError("Invalid SIQKVMN1 dimensions or flags")
    if data_offset < 64 or (data_offset & 63) != 0 or data_offset > len(blob):
        raise ValueError("Invalid SIQKVMN1 data_offset")
    n_vecs = (1 if (flags & SIOQ_KV_MEAN_FLAG_HAS_MU_K) else 0) + (1 if (flags & SIOQ_KV_MEAN_FLAG_HAS_MU_V) else 0)
    payload_bytes = num_layers * num_kv_heads * head_dim * elem_b * n_vecs
    if payload_bytes > len(blob) - data_offset:
        raise ValueError("Truncated SIQKVMN1 payload")
    payload = blob[data_offset : data_offset + payload_bytes]
    if _py_crc32c(payload, 0) != payload_crc:
        raise ValueError("SIQKVMN1 payload CRC32C mismatch")
    if dtype == SIOQ_KV_MEAN_DTYPE_FP16:
        for off in range(0, len(payload), 2):
            if (struct.unpack_from("<H", payload, off)[0] & 0x7C00) == 0x7C00:
                raise ValueError("Non-finite FP16 value in SIQKVMN1 payload")
    else:
        for off in range(0, len(payload), 4):
            if (struct.unpack_from("<I", payload, off)[0] & 0x7F800000) == 0x7F800000:
                raise ValueError("Non-finite FP32 value in SIQKVMN1 payload")
    return {
        "dtype": dtype,
        "num_layers": num_layers,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "flags": flags,
        "data_offset": data_offset,
        "payload_bytes": payload_bytes,
    }


class SioqTensorDesc(ctypes.Structure):
    _layout_ = "ms"
    _pack_ = 1
    _fields_ = [
        ("name", ctypes.c_char * 128),
        ("shard_index", ctypes.c_uint32),
        ("tier", ctypes.c_uint32),
        ("act_mode", ctypes.c_uint32),
        ("rotation", ctypes.c_uint32),
        ("scale_mode", ctypes.c_uint32),
        ("codebook", ctypes.c_uint32),
        ("rate_q4", ctypes.c_uint16),
        ("state_bits", ctypes.c_uint16),
        ("rows", ctypes.c_uint32),
        ("cols", ctypes.c_uint32),
        ("num_experts", ctypes.c_uint32),
        ("split_k_groups", ctypes.c_uint32),
        ("data_offset", ctypes.c_uint64),
        ("data_bytes", ctypes.c_uint64),
        ("scale_offset", ctypes.c_uint64),
        ("scale_bytes", ctypes.c_uint64),
        ("aux_offset", ctypes.c_uint64),
        ("aux_bytes", ctypes.c_uint64),
        ("rot_seed_left", ctypes.c_uint64),
        ("rot_seed_right", ctypes.c_uint64),
        ("payload_crc32", ctypes.c_uint32),
        ("reserved", ctypes.c_uint8 * 16),
    ]


assert ctypes.sizeof(SioqTensorDesc) == 256, f"Expected 256B descriptor, got {ctypes.sizeof(SioqTensorDesc)}"


class SioqTrellisCfg(ctypes.Structure):
    _fields_ = [
        ("rate_q4", ctypes.c_int),
        ("state_bits", ctypes.c_uint16),
        ("codebook", ctypes.c_int),
        ("open_chain", ctypes.c_bool),
        ("max_closures", ctypes.c_uint32),
        ("scale_override", ctypes.c_float),
    ]


class SioqTrellisStats(ctypes.Structure):
    _fields_ = [
        ("snr_db", ctypes.c_double),
        ("mse", ctypes.c_double),
        ("scale", ctypes.c_float),
        ("closed_rings", ctypes.c_uint32),
        ("total_rings", ctypes.c_uint32),
    ]


class SioqHessianCfg(ctypes.Structure):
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


class SioqHessianStats(ctypes.Structure):
    _fields_ = [
        ("unweighted_snr_db", ctypes.c_double),
        ("hessian_weighted_snr_db", ctypes.c_double),
        ("proxy_mse_ratio", ctypes.c_double),
    ]


class SioqUe8m0Packed(ctypes.Structure):
    _fields_ = [
        ("dict", ctypes.c_uint8 * 3),
        ("is_raw", ctypes.c_uint8),
        ("num_scales", ctypes.c_uint32),
        ("num_words", ctypes.c_uint32),
        ("num_superblocks", ctypes.c_uint32),
        ("num_exceptions", ctypes.c_uint32),
        ("words", ctypes.POINTER(ctypes.c_uint32)),
        ("sb_exc_offsets", ctypes.POINTER(ctypes.c_uint32)),
        ("exceptions", ctypes.POINTER(ctypes.c_uint8)),
    ]


class SioqTansModel(ctypes.Structure):
    _fields_ = [
        ("freq", ctypes.c_uint16 * 256),
        ("cum_freq", ctypes.c_uint16 * 257),
        ("dec_sym", ctypes.c_uint8 * 4096),
        ("dec_new_x", ctypes.c_uint16 * 4096),
        ("dec_nbits", ctypes.c_uint8 * 4096),
        ("enc_slot", ctypes.c_uint16 * 4096),
    ]


class SioqTansTable(ctypes.Structure):
    _fields_ = [
        ("model", SioqTansModel),
        ("num_rows", ctypes.c_uint32),
        ("row_len", ctypes.c_uint32),
        ("sb_byte_offsets", ctypes.POINTER(ctypes.c_uint32)),
        ("row_byte_lens", ctypes.POINTER(ctypes.c_uint16)),
        ("stream", ctypes.POINTER(ctypes.c_uint8)),
        ("stream_bytes", ctypes.c_size_t),
    ]


def default_dylib_path() -> Path:
    repo_root = Path(__file__).resolve().parent.parent
    ext = "dylib" if platform.system() == "Darwin" else "so"
    cand = repo_root / "build" / f"libsioq.{ext}"
    if cand.exists():
        return cand
    return repo_root / "build" / "libsioq.dylib"


def default_gpu_dylib_path() -> Path:
    repo_root = Path(__file__).resolve().parent.parent
    ext = "dylib" if platform.system() == "Darwin" else "so"
    return repo_root / "build" / f"libsioq_gpu.{ext}"


def default_metal_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "metal"


def load_libsioq(lib_path: Optional[Union[str, Path]] = None) -> ctypes.CDLL:
    path = Path(lib_path) if lib_path else default_dylib_path()
    if not path.exists():
        raise FileNotFoundError(
            f"libsioq shared library not found at {path}. Build it first with `make lib`."
        )
    lib = ctypes.CDLL(str(path))

    # Format / container API
    lib.sioq_ring128_group_bytes.argtypes = [ctypes.c_int]
    lib.sioq_ring128_group_bytes.restype = ctypes.c_size_t

    lib.sioq_writer_open.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.sioq_writer_open.restype = ctypes.c_int

    lib.sioq_writer_set_flags.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.sioq_writer_set_flags.restype = ctypes.c_int

    lib.sioq_writer_set_source_sha256.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.sioq_writer_set_source_sha256.restype = ctypes.c_int

    lib.sioq_writer_set_weights_sha256.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.sioq_writer_set_weights_sha256.restype = ctypes.c_int

    lib.sioq_writer_set_drafter_target_sha256.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.sioq_writer_set_drafter_target_sha256.restype = ctypes.c_int

    lib.sioq_writer_set_version.argtypes = [ctypes.c_void_p, ctypes.c_uint16]
    lib.sioq_writer_set_version.restype = ctypes.c_int

    lib.sioq_writer_set_layout_abi.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32]
    lib.sioq_writer_set_layout_abi.restype = ctypes.c_int

    lib.sioq_writer_set_tile_geometry.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint16,
        ctypes.c_uint16,
        ctypes.c_uint16,
        ctypes.c_uint16,
    ]
    lib.sioq_writer_set_tile_geometry.restype = ctypes.c_int

    lib.sioq_reader_layout_abi.argtypes = [ctypes.c_void_p]
    lib.sioq_reader_layout_abi.restype = ctypes.c_int

    lib.sioq_reader_payload_align.argtypes = [ctypes.c_void_p]
    lib.sioq_reader_payload_align.restype = ctypes.c_uint32

    lib.sioq_crc32c.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
    lib.sioq_crc32c.restype = ctypes.c_uint32

    lib.sioq_reader_version_major.argtypes = [ctypes.c_void_p]
    lib.sioq_reader_version_major.restype = ctypes.c_uint16

    lib.sioq_reader_version_minor.argtypes = [ctypes.c_void_p]
    lib.sioq_reader_version_minor.restype = ctypes.c_uint16

    lib.sioq_reader_flags.argtypes = [ctypes.c_void_p]
    lib.sioq_reader_flags.restype = ctypes.c_uint32

    lib.sioq_reader_source_sha256.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.sioq_reader_source_sha256.restype = ctypes.c_bool

    lib.sioq_reader_weights_sha256.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.sioq_reader_weights_sha256.restype = ctypes.c_bool

    lib.sioq_writer_add_tensor.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(SioqTensorDesc),
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.sioq_writer_add_tensor.restype = ctypes.c_int

    lib.sioq_writer_finalize.argtypes = [ctypes.c_void_p]
    lib.sioq_writer_finalize.restype = ctypes.c_int

    lib.sioq_writer_close.argtypes = [ctypes.c_void_p]
    lib.sioq_writer_close.restype = None

    lib.sioq_reader_open.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
    lib.sioq_reader_open.restype = ctypes.c_int

    lib.sioq_reader_tensor_count.argtypes = [ctypes.c_void_p]
    lib.sioq_reader_tensor_count.restype = ctypes.c_uint32

    lib.sioq_reader_shard_count.argtypes = [ctypes.c_void_p]
    lib.sioq_reader_shard_count.restype = ctypes.c_uint32

    lib.sioq_reader_profile.argtypes = [ctypes.c_void_p]
    lib.sioq_reader_profile.restype = ctypes.c_int

    lib.sioq_reader_tensor_at.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.sioq_reader_tensor_at.restype = ctypes.POINTER(SioqTensorDesc)

    lib.sioq_reader_find_tensor.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.sioq_reader_find_tensor.restype = ctypes.POINTER(SioqTensorDesc)

    lib.sioq_reader_tensor_views.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(SioqTensorDesc),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.sioq_reader_tensor_views.restype = ctypes.c_int

    lib.sioq_reader_verify_all.argtypes = [ctypes.c_void_p]
    lib.sioq_reader_verify_all.restype = ctypes.c_int

    lib.sioq_compute_weights_sha256.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.sioq_compute_weights_sha256.restype = ctypes.c_int

    lib.sioq_repack_abi.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_uint64,
    ]
    lib.sioq_repack_abi.restype = ctypes.c_int

    # v0.9.0 HI8 / HI6 / HI4 codecs
    lib.sioq_hi8_encode.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_uint16),
    ]
    lib.sioq_hi8_encode.restype = ctypes.c_int

    lib.sioq_hi8_decode.argtypes = [
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.sioq_hi8_decode.restype = ctypes.c_int

    lib.sioq_hi6_encode.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint16),
    ]
    lib.sioq_hi6_encode.restype = ctypes.c_int

    lib.sioq_hi6_decode.argtypes = [
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.sioq_hi6_decode.restype = ctypes.c_int

    lib.sioq_hi4_encode_packed.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_bool,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.sioq_hi4_encode_packed.restype = ctypes.c_int

    lib.sioq_hi4_decode_packed.argtypes = [
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.sioq_hi4_decode_packed.restype = ctypes.c_int

    lib.sioq_reader_close.argtypes = [ctypes.c_void_p]
    lib.sioq_reader_close.restype = None

    # Trellis API
    lib.sioq_trellis_encode_matrix.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(SioqTrellisCfg),
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(SioqTrellisStats),
    ]
    lib.sioq_trellis_encode_matrix.restype = ctypes.c_int

    lib.sioq_trellis_decode_matrix.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(SioqTrellisCfg),
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.sioq_trellis_decode_matrix.restype = ctypes.c_int

    # Hessian LDL/GPTQ API
    lib.sioq_hessian_accumulate.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.sioq_hessian_accumulate.restype = ctypes.c_int

    lib.sioq_hessian_quantize_matrix.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(SioqTrellisCfg),
        ctypes.POINTER(SioqHessianCfg),
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(SioqHessianStats),
    ]
    lib.sioq_hessian_quantize_matrix.restype = ctypes.c_int

    # L0 UE8M0 Packer API
    lib.sioq_ue8m0_pack.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(SioqUe8m0Packed),
    ]
    lib.sioq_ue8m0_pack.restype = ctypes.c_int

    lib.sioq_ue8m0_decode_all.argtypes = [
        ctypes.POINTER(SioqUe8m0Packed),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.sioq_ue8m0_decode_all.restype = ctypes.c_int

    lib.sioq_ue8m0_packed_bytes.argtypes = [ctypes.POINTER(SioqUe8m0Packed)]
    lib.sioq_ue8m0_packed_bytes.restype = ctypes.c_size_t

    lib.sioq_ue8m0_free.argtypes = [ctypes.POINTER(SioqUe8m0Packed)]
    lib.sioq_ue8m0_free.restype = None

    # L0 Row-Framed tANS API
    lib.sioq_tans_build_model.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.POINTER(SioqTansModel),
    ]
    lib.sioq_tans_build_model.restype = ctypes.c_int

    lib.sioq_tans_encode_rows.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(SioqTansModel),
        ctypes.POINTER(SioqTansTable),
    ]
    lib.sioq_tans_encode_rows.restype = ctypes.c_int

    lib.sioq_tans_decode_row.argtypes = [
        ctypes.POINTER(SioqTansTable),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.sioq_tans_decode_row.restype = ctypes.c_int

    lib.sioq_tans_total_bytes.argtypes = [ctypes.POINTER(SioqTansTable)]
    lib.sioq_tans_total_bytes.restype = ctypes.c_size_t

    lib.sioq_tans_free.argtypes = [ctypes.POINTER(SioqTansTable)]
    lib.sioq_tans_free.restype = None

    return lib


def load_libsioq_gpu(gpu_lib_path: Optional[Union[str, Path]] = None) -> Optional[ctypes.CDLL]:
    path = Path(gpu_lib_path) if gpu_lib_path else default_gpu_dylib_path()
    if not path.exists():
        return None
    lib = ctypes.CDLL(str(path))
    lib.sioq_gpu_enc_create.argtypes = [ctypes.c_char_p]
    lib.sioq_gpu_enc_create.restype = ctypes.c_void_p

    lib.sioq_gpu_enc_destroy.argtypes = [ctypes.c_void_p]
    lib.sioq_gpu_enc_destroy.restype = None

    lib.sioq_gpu_encode_matrix_p1.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint16,
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.sioq_gpu_encode_matrix_p1.restype = ctypes.c_int

    lib.sioq_gpu_encode_matrix_p1_slice.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint16,
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.sioq_gpu_encode_matrix_p1_slice.restype = ctypes.c_int

    lib.sioq_gpu_encode_experts_p1.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint16,
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.sioq_gpu_encode_experts_p1.restype = ctypes.c_int

    if hasattr(lib, "sioq_gpu_encode_matrix_p1_ex"):
        lib.sioq_gpu_encode_matrix_p1_ex.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint16,
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint32,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.sioq_gpu_encode_matrix_p1_ex.restype = ctypes.c_int

    if hasattr(lib, "sioq_gpu_encode_matrix_p1_hessian_slice"):
        lib.sioq_gpu_encode_matrix_p1_hessian_slice.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint16,
            ctypes.c_int,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.sioq_gpu_encode_matrix_p1_hessian_slice.restype = ctypes.c_int
    return lib


class SioqGpuEncoder:
    """Managed Metal GPU Viterbi encoder handle with clean lifecycle & CPU fallback."""

    def __init__(
        self,
        gpu_lib_path: Optional[Union[str, Path]] = None,
        metal_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        self.lib = load_libsioq_gpu(gpu_lib_path)
        self.ctx: Optional[int] = None
        if self.lib is not None:
            mdir = str(metal_dir or default_metal_dir()).encode("utf-8")
            ctx = self.lib.sioq_gpu_enc_create(mdir)
            if ctx:
                self.ctx = int(ctx)

    @property
    def available(self) -> bool:
        return self.lib is not None and self.ctx is not None

    def encode_matrix_p1(
        self,
        w_ptr: Any,
        rows: int,
        cols: int,
        rate_q4: int,
        open_chain: bool,
        codebook: int,
        seed_left: int,
        seed_right: int,
        out_striped_ptr: Any,
        out_scales_ptr: Any,
        out_seeds_ptr: Any = None,
        compute_snr: bool = True,
    ) -> float:
        assert self.lib is not None and self.ctx is not None
        snr_c = ctypes.c_float(0.0)
        rc = self.lib.sioq_gpu_encode_matrix_p1(
            ctypes.c_void_p(self.ctx),
            w_ptr,
            ctypes.c_uint32(rows),
            ctypes.c_uint32(cols),
            ctypes.c_uint16(rate_q4),
            ctypes.c_int(1 if open_chain else 0),
            ctypes.c_uint32(codebook),
            ctypes.c_uint64(seed_left),
            ctypes.c_uint64(seed_right),
            out_striped_ptr,
            out_scales_ptr,
            out_seeds_ptr,
            ctypes.byref(snr_c) if compute_snr else None,
        )
        if rc != SIOQ_OK:
            raise RuntimeError(f"sioq_gpu_encode_matrix_p1 failed with status {rc}")
        return float(snr_c.value)

    def encode_matrix_p1_slice(
        self,
        w_ptr: Any,
        rows: int,
        cols: int,
        global_rows: int,
        row_offset: int,
        rate_q4: int,
        open_chain: bool,
        codebook: int,
        seed_left: int,
        seed_right: int,
        out_striped_ptr: Any,
        out_scales_ptr: Any,
        out_seeds_ptr: Any = None,
        compute_snr: bool = True,
    ) -> Tuple[float, float]:
        assert self.lib is not None and self.ctx is not None
        sig_c = ctypes.c_double(0.0)
        err_c = ctypes.c_double(0.0)
        rc = self.lib.sioq_gpu_encode_matrix_p1_slice(
            ctypes.c_void_p(self.ctx),
            w_ptr,
            ctypes.c_uint32(rows),
            ctypes.c_uint32(cols),
            ctypes.c_uint32(global_rows),
            ctypes.c_uint32(row_offset),
            ctypes.c_uint16(rate_q4),
            ctypes.c_int(1 if open_chain else 0),
            ctypes.c_uint32(codebook),
            ctypes.c_uint64(seed_left),
            ctypes.c_uint64(seed_right),
            out_striped_ptr,
            out_scales_ptr,
            out_seeds_ptr,
            ctypes.byref(sig_c) if compute_snr else None,
            ctypes.byref(err_c) if compute_snr else None,
            None,
        )
        if rc != SIOQ_OK:
            raise RuntimeError(f"sioq_gpu_encode_matrix_p1_slice failed with status {rc}")
        return float(sig_c.value), float(err_c.value)

    def encode_matrix_p1_ex(
        self,
        w_ptr: Any,
        rows: int,
        cols: int,
        rate_q4: int,
        state_bits: int,
        open_chain: bool,
        ls_refit: bool,
        codebook: int,
        seed_left: int,
        seed_right: int,
        out_striped_ptr: Any,
        out_scales_ptr: Any,
        out_seeds_ptr: Any = None,
        compute_snr: bool = True,
    ) -> float:
        assert self.lib is not None and self.ctx is not None
        if not hasattr(self.lib, "sioq_gpu_encode_matrix_p1_ex"):
            if state_bits != 12:
                raise RuntimeError("GPU library does not support state_bits=16 (rebuild libsioq_gpu)")
            return self.encode_matrix_p1(
                w_ptr, rows, cols, rate_q4, open_chain, codebook, seed_left, seed_right,
                out_striped_ptr, out_scales_ptr, out_seeds_ptr, compute_snr=compute_snr,
            )
        snr_c = ctypes.c_float(0.0)
        rc = self.lib.sioq_gpu_encode_matrix_p1_ex(
            ctypes.c_void_p(self.ctx),
            w_ptr,
            ctypes.c_uint32(rows),
            ctypes.c_uint32(cols),
            ctypes.c_uint32(rows),
            ctypes.c_uint32(0),
            ctypes.c_uint16(rate_q4),
            ctypes.c_uint32(state_bits),
            ctypes.c_int(1 if open_chain else 0),
            ctypes.c_int(1 if ls_refit else 0),
            ctypes.c_uint32(codebook),
            ctypes.c_uint64(seed_left),
            ctypes.c_uint64(seed_right),
            out_striped_ptr,
            out_scales_ptr,
            out_seeds_ptr,
            None,
            None,
            ctypes.byref(snr_c) if compute_snr else None,
        )
        if rc != SIOQ_OK:
            raise RuntimeError(f"sioq_gpu_encode_matrix_p1_ex failed with status {rc}")
        return float(snr_c.value)

    def encode_matrix_p1_hessian(
        self,
        w_ptr: Any,
        h_diag_ptr: Any,
        expert_out_dim: int,
        rows: int,
        cols: int,
        rate_q4: int,
        open_chain: bool,
        codebook: int,
        prox_iters: int,
        seed_left: int,
        seed_right: int,
        out_striped_ptr: Any,
        out_scales_ptr: Any,
        out_seeds_ptr: Any = None,
        compute_snr: bool = True,
    ) -> float:
        assert self.lib is not None and self.ctx is not None
        snr_c = ctypes.c_float(0.0)
        rc = self.lib.sioq_gpu_encode_matrix_p1_hessian_slice(
            ctypes.c_void_p(self.ctx),
            w_ptr,
            h_diag_ptr,
            ctypes.c_uint32(expert_out_dim),
            ctypes.c_uint32(rows),
            ctypes.c_uint32(cols),
            ctypes.c_uint32(rows),
            ctypes.c_uint32(0),
            ctypes.c_uint16(rate_q4),
            ctypes.c_int(1 if open_chain else 0),
            ctypes.c_uint32(codebook),
            ctypes.c_uint32(prox_iters),
            ctypes.c_uint64(seed_left),
            ctypes.c_uint64(seed_right),
            out_striped_ptr,
            out_scales_ptr,
            out_seeds_ptr,
            None,
            None,
            None,
            None,
            ctypes.byref(snr_c) if compute_snr else None,
        )
        if rc != SIOQ_OK:
            raise RuntimeError(f"sioq_gpu_encode_matrix_p1_hessian_slice failed with status {rc}")
        return float(snr_c.value)

    def close(self) -> None:
        if self.lib is not None and self.ctx is not None:
            self.lib.sioq_gpu_enc_destroy(ctypes.c_void_p(self.ctx))
            self.ctx = None

    def __enter__(self) -> "SioqGpuEncoder":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def should_use_gpu(use_gpu: Optional[bool], gpu_lib_path: Optional[Union[str, Path]] = None) -> bool:
    if use_gpu is False:
        return False
    if use_gpu is True:
        return True
    p = Path(gpu_lib_path) if gpu_lib_path else default_gpu_dylib_path()
    return p.exists()


# =============================================================================
# 2. Pure-Python Streaming Safetensors Reader & Vectorized NumPy Dequantizers
# =============================================================================

DTYPE_ITEMSIZE: Dict[str, int] = {
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "U16": 2,
    "I16": 2,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E8M0": 1,
}

_FP4_E2M1_TABLE = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def _require_numpy(context: str) -> Any:
    if np is None:
        raise RuntimeError(
            f"NumPy is required for {context}. Run with a Python environment that has numpy installed."
        )
    return np


_FP4_E2M1_LUT_NP: Any = None
_FP8_E4M3_LUT_NP: Any = None


def _get_fp4_lut() -> Any:
    global _FP4_E2M1_LUT_NP
    if _FP4_E2M1_LUT_NP is None:
        nplib = _require_numpy("MXFP4 dequantization")
        _FP4_E2M1_LUT_NP = nplib.array(_FP4_E2M1_TABLE, dtype=nplib.float32)
    return _FP4_E2M1_LUT_NP


def _get_fp8_lut() -> Any:
    global _FP8_E4M3_LUT_NP
    if _FP8_E4M3_LUT_NP is None:
        nplib = _require_numpy("FP8 E4M3 dequantization")
        lut = nplib.zeros(256, dtype=nplib.float32)
        for b in range(256):
            s = -1.0 if (b & 0x80) else 1.0
            e = (b >> 3) & 0x0F
            m = b & 0x07
            if e == 0:
                val = (m / 8.0) * (2.0 ** -6)
            elif e == 15 and m == 7:
                val = 0.0
            else:
                val = (1.0 + m / 8.0) * (2.0 ** (e - 7))
            lut[b] = s * val
        _FP8_E4M3_LUT_NP = lut
    return _FP8_E4M3_LUT_NP


def bf16_or_f16_bytes_to_f32_np(raw: bytes, dtype: str, shape: Tuple[int, ...]) -> Any:
    nplib = _require_numpy("BF16/F16 vectorized decode")
    if dtype == "BF16":
        u16 = nplib.frombuffer(raw, dtype=nplib.uint16)
        u32 = u16.astype(nplib.uint32) << 16
        return u32.view(nplib.float32).reshape(shape)
    if dtype == "F16":
        return nplib.frombuffer(raw, dtype=nplib.float16).astype(nplib.float32).reshape(shape)
    if dtype == "F32":
        return nplib.frombuffer(raw, dtype=nplib.float32).reshape(shape)
    raise ValueError(f"Unsupported float scale/bias dtype: {dtype}")


def ue8m0_to_f32_np(u8: Any) -> Any:
    nplib = _require_numpy("UE8M0 decode")
    u32 = u8.astype(nplib.uint32) << 23
    out = u32.view(nplib.float32)
    return nplib.where(u8 == 0, nplib.float32(2.0 ** -127), out)


def dequant_mlx_affine(
    w_raw: bytes,
    w_shape: Sequence[int],
    s_raw: bytes,
    s_shape: Sequence[int],
    b_raw: bytes,
    bits: int,
    group_size: int = 64,
    scale_dtype: str = "BF16",
    bias_dtype: str = "BF16",
) -> Any:
    """
    Fast vectorized NumPy dequantizer for MLX affine packed U32 weights:
      bits in {4, 5, 6, 8}, group_size=64 (default), BF16/F16/F32 scales & biases.
    Supports both 2D [out, in_packed] and 3D [E, out, in_packed] switch_mlp banks!
    Returns contiguous float32 ndarray of shape (*w_shape[:-1], in_dim).
    """
    nplib = _require_numpy("MLX affine dequantization")
    if bits not in (4, 5, 6, 8):
        raise ValueError(f"Unsupported MLX affine bits={bits}; expected one of {{4, 5, 6, 8}}")

    lead_shape = tuple(int(d) for d in w_shape[:-1])
    in_packed = int(w_shape[-1])
    u32 = nplib.frombuffer(w_raw, dtype=nplib.uint32).reshape(*lead_shape, in_packed)

    if bits == 8:
        q = u32.view(nplib.uint8).reshape(*lead_shape, in_packed * 4).astype(nplib.float32)
    elif bits == 4:
        shifts = nplib.arange(0, 32, 4, dtype=nplib.uint32)
        q = ((u32[..., None] >> shifts) & nplib.uint32(0x0F)).reshape(
            *lead_shape, in_packed * 8
        ).astype(nplib.float32)
    elif bits == 6:
        # 3 uint32 words (96 bits) -> 16 unsigned 6-bit integers (LSB-first)
        if in_packed % 3 != 0:
            raise ValueError(f"MLX 6-bit packed dim {in_packed} not divisible by 3")
        w3 = u32.reshape(*lead_shape, in_packed // 3, 3)
        q_blk = nplib.empty((*lead_shape, in_packed // 3, 16), dtype=nplib.uint8)
        for i in range(16):
            bp = 6 * i
            wi = bp // 32
            bo = bp % 32
            if bo + 6 <= 32:
                val = (w3[..., wi] >> bo) & nplib.uint32(0x3F)
            else:
                val = ((w3[..., wi] >> bo) | (w3[..., wi + 1] << (32 - bo))) & nplib.uint32(0x3F)
            q_blk[..., i] = val.astype(nplib.uint8)
        q = q_blk.reshape(*lead_shape, (in_packed // 3) * 16).astype(nplib.float32)
    else:  # bits == 5
        # 5 uint32 words (160 bits) -> 32 unsigned 5-bit integers (LSB-first)
        if in_packed % 5 != 0:
            raise ValueError(f"MLX 5-bit packed dim {in_packed} not divisible by 5")
        w5 = u32.reshape(*lead_shape, in_packed // 5, 5)
        q_blk = nplib.empty((*lead_shape, in_packed // 5, 32), dtype=nplib.uint8)
        for i in range(32):
            bp = 5 * i
            wi = bp // 32
            bo = bp % 32
            if bo + 5 <= 32:
                val = (w5[..., wi] >> bo) & nplib.uint32(0x1F)
            else:
                val = ((w5[..., wi] >> bo) | (w5[..., wi + 1] << (32 - bo))) & nplib.uint32(0x1F)
            q_blk[..., i] = val.astype(nplib.uint8)
        q = q_blk.reshape(*lead_shape, (in_packed // 5) * 32).astype(nplib.float32)

    s_tuple = tuple(int(d) for d in s_shape)
    sc = bf16_or_f16_bytes_to_f32_np(s_raw, scale_dtype, s_tuple)
    bi = bf16_or_f16_bytes_to_f32_np(b_raw, bias_dtype, s_tuple)
    q_g = q.reshape(*s_tuple, group_size)
    out = (q_g * sc[..., None] + bi[..., None]).reshape(*lead_shape, -1)
    return nplib.ascontiguousarray(out, dtype=nplib.float32)


def dequant_dsv41f_mxfp4(
    w_raw: bytes,
    w_shape: Sequence[int],
    s_raw: bytes,
    s_shape: Sequence[int],
) -> Any:
    """
    Fast vectorized NumPy dequantizer for DeepSeek-V4.1-Flash native MXFP4:
      I8 packed FP4 E2M1 nibbles [..., K/2] + F8_E8M0 [..., K/32] -> F32 [..., K].
    """
    nplib = _require_numpy("DeepSeek-V4.1-Flash MXFP4 dequantization")
    fp4_lut = _get_fp4_lut()
    lead = tuple(int(d) for d in w_shape[:-1])
    k2 = int(w_shape[-1])
    u8 = nplib.frombuffer(w_raw, dtype=nplib.uint8).reshape(*lead, k2)
    nib = nplib.empty((*lead, k2 * 2), dtype=nplib.uint8)
    nib[..., 0::2] = u8 & 0x0F
    nib[..., 1::2] = u8 >> 4
    s_tuple = tuple(int(d) for d in s_shape)
    vals = fp4_lut[nib].reshape(*s_tuple, 32)
    sc = ue8m0_to_f32_np(nplib.frombuffer(s_raw, dtype=nplib.uint8).reshape(s_tuple))
    out = (vals * sc[..., None]).reshape(*lead, k2 * 2)
    return nplib.ascontiguousarray(out, dtype=nplib.float32)


def dequant_dsv41f_fp8(
    w_raw: bytes,
    w_shape: Sequence[int],
    s_raw: bytes,
    s_shape: Sequence[int],
) -> Any:
    """
    Fast vectorized NumPy dequantizer for DeepSeek-V4.1-Flash native FP8 E4M3:
      F8_E4M3 [R, K] + F8_E8M0 [R/32, K/32] -> F32 [R, K].
    """
    nplib = _require_numpy("DeepSeek-V4.1-Flash FP8 dequantization")
    fp8_lut = _get_fp8_lut()
    r, k = int(w_shape[0]), int(w_shape[1])
    u8 = nplib.frombuffer(w_raw, dtype=nplib.uint8).reshape(r, k)
    vals = fp8_lut[u8]
    sc = ue8m0_to_f32_np(nplib.frombuffer(s_raw, dtype=nplib.uint8).reshape(tuple(int(d) for d in s_shape)))
    sc_full = nplib.repeat(nplib.repeat(sc, 32, axis=0), 32, axis=1)[:r, :k]
    return nplib.ascontiguousarray(vals * sc_full, dtype=nplib.float32)


def read_safetensors_header(path: Union[str, Path]) -> Tuple[int, Dict[str, Any]]:
    """Parses 8-byte LE header length + JSON header from a .safetensors file."""
    with open(path, "rb") as f:
        raw_len = f.read(8)
        if len(raw_len) < 8:
            raise ValueError(f"Truncated safetensors file: {path}")
        header_len = struct.unpack("<Q", raw_len)[0]
        header_bytes = f.read(header_len)
        if len(header_bytes) < header_len:
            raise ValueError(f"Truncated safetensors header in: {path}")
        header = json.loads(header_bytes.decode("utf-8"))
        return 8 + header_len, header


def iter_safetensors(
    input_path: Union[str, Path],
) -> Iterator[Tuple[str, str, List[int], bytes]]:
    """
    Streams (name, dtype, shape, raw_bytes) from a single .safetensors file or
    all .safetensors files in a directory without loading the whole file at once.
    """
    p = Path(input_path)
    if p.is_dir():
        files = sorted(p.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"No .safetensors files found in {p}")
    elif p.is_file():
        files = [p]
    else:
        raise FileNotFoundError(f"Input path does not exist: {p}")

    for sf_path in files:
        data_base, header = read_safetensors_header(sf_path)
        entries = [
            (name, meta)
            for name, meta in header.items()
            if name != "__metadata__" and isinstance(meta, dict)
        ]
        entries.sort(key=lambda item: item[1]["data_offsets"][0])
        with open(sf_path, "rb") as f:
            for name, meta in entries:
                dtype = meta["dtype"]
                shape = list(meta["shape"])
                start, end = meta["data_offsets"]
                f.seek(data_base + start)
                raw = f.read(end - start)
                if len(raw) != end - start:
                    raise IOError(f"Short read for tensor '{name}' in {sf_path}")
                yield name, dtype, shape, raw


def bytes_to_f32_array(dtype: str, raw: bytes) -> ctypes.Array:
    """Converts raw F32 / F16 / BF16 bytes into a contiguous ctypes c_float array."""
    if np is not None:
        if dtype == "F32":
            arr_np = np.frombuffer(raw, dtype=np.float32).copy()
        elif dtype == "F16":
            arr_np = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        elif dtype == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16)
            arr_np = (u16.astype(np.uint32) << 16).view(np.float32).copy()
        else:
            raise ValueError(f"Cannot convert dtype '{dtype}' to F32")
        arr_np = np.ascontiguousarray(arr_np, dtype=np.float32)
        return (ctypes.c_float * arr_np.size).from_buffer(arr_np)

    if dtype == "F32":
        n = len(raw) // 4
        arr = (ctypes.c_float * n)()
        ctypes.memmove(arr, raw, len(raw))
        return arr
    elif dtype == "F16":
        n = len(raw) // 2
        vals = struct.unpack(f"<{n}e", raw)
        return (ctypes.c_float * n)(*vals)
    elif dtype == "BF16":
        n = len(raw) // 2
        u16s = struct.unpack(f"<{n}H", raw)
        f32_bytes = struct.pack(f"<{n}I", *(u << 16 for u in u16s))
        arr = (ctypes.c_float * n)()
        ctypes.memmove(arr, f32_bytes, len(f32_bytes))
        return arr
    else:
        raise ValueError(f"Cannot convert dtype '{dtype}' to F32")


def _encode_tensor_payload(dtype: str, data: Any) -> bytes:
    if isinstance(data, (bytes, bytearray, memoryview)):
        return bytes(data)
    seq = list(data)
    if dtype == "F32":
        return struct.pack(f"<{len(seq)}f", *seq)
    elif dtype == "F16":
        return struct.pack(f"<{len(seq)}e", *seq)
    elif dtype == "BF16":
        f32_raw = struct.pack(f"<{len(seq)}f", *seq)
        u32s = struct.unpack(f"<{len(seq)}I", f32_raw)
        bf16s = []
        for u in u32s:
            rounding = 0x7FFF + ((u >> 16) & 1)
            bf16s.append(((u + rounding) >> 16) & 0xFFFF)
        return struct.pack(f"<{len(bf16s)}H", *bf16s)
    elif dtype in ("U32",):
        return struct.pack(f"<{len(seq)}I", *seq)
    elif dtype in ("U8", "I8", "F8_E4M3", "F8_E8M0"):
        return bytes(int(v) & 0xFF for v in seq)
    else:
        raise ValueError(f"Unsupported mock safetensors dtype: {dtype}")


def write_mock_safetensors(
    path: Union[str, Path],
    tensors_dict: Dict[str, Union[Tuple[str, Sequence[int], Any], Dict[str, Any]]],
    metadata: Optional[Dict[str, str]] = None,
) -> Path:
    """Pure-Python safetensors writer helper for unit tests and mock benchmarks."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    header: Dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)

    chunks: List[bytes] = []
    offset = 0
    for name, spec in tensors_dict.items():
        if isinstance(spec, dict):
            dtype = spec["dtype"]
            shape = list(spec["shape"])
            raw = _encode_tensor_payload(dtype, spec["data"])
        else:
            dtype, shape, data = spec
            shape = list(shape)
            raw = _encode_tensor_payload(dtype, data)

        expected_elems = 1
        for d in shape:
            expected_elems *= int(d)
        itemsize = DTYPE_ITEMSIZE.get(dtype)
        if itemsize is not None and len(raw) != expected_elems * itemsize:
            raise ValueError(
                f"Tensor '{name}' byte length {len(raw)} != shape {shape} * {itemsize}"
            )
        end = offset + len(raw)
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, end],
        }
        chunks.append(raw)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad

    with open(out_path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in chunks:
            f.write(chunk)
    return out_path


# =============================================================================
# 3. Deterministic Seeds, Layer Parsing, Hessian Loader & Serialization Helpers
# =============================================================================

def derive_rot_seeds(tensor_name: str) -> Tuple[int, int]:
    """Deterministic 64-bit left/right FWHT-128 sign seeds derived from tensor name."""
    h = hashlib.sha256(tensor_name.encode("utf-8")).digest()
    seed_l, seed_r = struct.unpack("<QQ", h[:16])
    return seed_l or 1, seed_r or 2


def parse_layer_spec(spec: Optional[str], available: Sequence[int]) -> List[int]:
    """Parses layer specs like '3-44', '3', '0,1,15,35-39' against available layer IDs."""
    avail_sorted = sorted(set(int(x) for x in available))
    if not spec or spec.strip().lower() == "all":
        return avail_sorted
    avail_set = set(avail_sorted)
    selected: Set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            for x in range(lo, hi + 1):
                if x in avail_set:
                    selected.add(x)
        else:
            x = int(part)
            if x in avail_set:
                selected.add(x)
    return sorted(selected)


def load_calib_hessian(path: Optional[Union[str, Path]]) -> Optional[Dict[str, Any]]:
    """Loads optional `.npz` calibration Hessian archive (full H [K,K] or diag [K] + router_counts)."""
    if not path:
        return None
    nplib = _require_numpy("loading --calib-hessian .npz archive")
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Calibration Hessian archive not found: {p}")
    z = nplib.load(str(p), allow_pickle=False)
    return {k: z[k] for k in z.files}


def lookup_hessian_for_tensor(
    calib: Optional[Dict[str, Any]],
    tensor_name: str,
    alt_keys: Sequence[str] = (),
) -> Optional[Any]:
    if not calib:
        return None
    for k in (tensor_name, f"{tensor_name}.H", f"{tensor_name}.hessian", *alt_keys):
        if k in calib:
            return calib[k]
    return None


def serialize_ue8m0_packed(packed: SioqUe8m0Packed) -> bytes:
    """Serializes sioq_ue8m0_packed_t into a deterministic 4-byte-header binary blob
    matching TensorFold-sioq (`ue8m0ParseHeader`) and mlx-serve-sioq (`ue8m0DecodeBlob`)."""
    hdr = struct.pack(
        "<BBBB",
        packed.dict[0],
        packed.dict[1],
        packed.dict[2],
        packed.is_raw,
    )
    parts = [hdr]
    if packed.is_raw:
        if packed.num_scales > 0 and packed.exceptions:
            parts.append(ctypes.string_at(packed.exceptions, packed.num_scales))
    else:
        if packed.num_words > 0 and packed.words:
            parts.append(ctypes.string_at(packed.words, packed.num_words * 4))
        if packed.num_superblocks > 0 and packed.sb_exc_offsets:
            parts.append(ctypes.string_at(packed.sb_exc_offsets, packed.num_superblocks * 4))
        if packed.num_exceptions > 0 and packed.exceptions:
            parts.append(ctypes.string_at(packed.exceptions, packed.num_exceptions))
    return b"".join(parts)


def serialize_tans_aux(table: SioqTansTable) -> bytes:
    """Serializes row-framed tANS metadata (freq[256] + superblock offsets + row lengths)."""
    hdr = struct.pack("<III", table.num_rows, table.row_len, table.stream_bytes)
    freq_bytes = ctypes.string_at(ctypes.byref(table.model.freq), 256 * 2)
    num_sb = (table.num_rows + 15) // 16
    sb_bytes = ctypes.string_at(table.sb_byte_offsets, num_sb * 4) if num_sb > 0 else b""
    lens_bytes = ctypes.string_at(table.row_byte_lens, table.num_rows * 2) if table.num_rows > 0 else b""
    return hdr + freq_bytes + sb_bytes + lens_bytes


def serialize_tans_blob(table: SioqTansTable) -> bytes:
    """Serializes a self-contained row-framed tANS blob matching TensorFold TansBlob.parse:
    [512B freq (u16 LE x 256)] [num_sbs * 4B sb_byte_offsets (u32 LE)]
    [num_rows * 2B row_byte_lens (u16 LE)] [stream_bytes] [8B zero pad]."""
    freq_bytes = ctypes.string_at(ctypes.byref(table.model.freq), 256 * 2)
    num_sb = (table.num_rows + 15) // 16
    sb_bytes = ctypes.string_at(table.sb_byte_offsets, num_sb * 4) if num_sb > 0 else b""
    lens_bytes = ctypes.string_at(table.row_byte_lens, table.num_rows * 2) if table.num_rows > 0 else b""
    stream_bytes = ctypes.string_at(table.stream, table.stream_bytes) if table.stream_bytes > 0 else b""
    return freq_bytes + sb_bytes + lens_bytes + stream_bytes + (b"\x00" * 8)


def _safe_symlink(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(src.resolve(), dst)


def _pack_ue8m0_bytes(lib: ctypes.CDLL, raw_scales: bytes) -> Tuple[bytes, int, bool, List[int]]:
    n_scales = len(raw_scales)
    in_arr = (ctypes.c_uint8 * n_scales).from_buffer_copy(raw_scales)
    packed = SioqUe8m0Packed()
    rc = lib.sioq_ue8m0_pack(in_arr, n_scales, None, ctypes.byref(packed))
    if rc != SIOQ_OK:
        raise RuntimeError(f"sioq_ue8m0_pack failed: {rc}")
    try:
        blob = serialize_ue8m0_packed(packed)
        packed_sz = int(lib.sioq_ue8m0_packed_bytes(ctypes.byref(packed)))
        is_raw = bool(packed.is_raw)
        d3 = [int(packed.dict[0]), int(packed.dict[1]), int(packed.dict[2])]
        return blob, packed_sz, is_raw, d3
    finally:
        lib.sioq_ue8m0_free(ctypes.byref(packed))


# =============================================================================
# 4. Generic Streaming Converter (Backwards-Compatible + Auto GPU P1)
# =============================================================================

def convert_safetensors_to_sioq(
    input_path: Union[str, Path],
    output_dir: Union[str, Path],
    profile: str = "P1",
    rate: float = 3.00,
    state_bits: int = 12,
    open_chain: bool = False,
    shard_gib: float = 16.0,
    verify: bool = True,
    lib_path: Optional[Union[str, Path]] = None,
    gpu_lib_path: Optional[Union[str, Path]] = None,
    metal_dir: Optional[Union[str, Path]] = None,
    use_gpu: Optional[bool] = None,
    calib_hessian: Optional[Union[str, Path]] = None,
    format_version: int = 8,
    quiet: bool = False,
) -> Dict[str, Any]:
    """
    Streams tensors from `input_path` (.safetensors file or dir) and encodes them
    into a multi-shard page-aligned `.sioq` container in `output_dir`.
    """
    if profile not in PROFILE_NAME_TO_ENUM:
        raise ValueError(f"Invalid profile '{profile}'; expected one of {list(PROFILE_NAME_TO_ENUM)}")
    if rate not in RATE_BPW_TO_Q4:
        raise ValueError(f"Unsupported rate {rate}; expected one of {sorted(RATE_BPW_TO_Q4)}")
    if state_bits not in (12, 16):
        raise ValueError("state_bits must be 12 or 16")
    if format_version not in (5, 6, 7, 8):
        raise ValueError("format_version must be 5, 6, 7, or 8")

    lib = load_libsioq(lib_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    calib = load_calib_hessian(calib_hessian)

    gpu_enc: Optional[SioqGpuEncoder] = None
    if profile == "P1" and state_bits == 12 and should_use_gpu(use_gpu, gpu_lib_path):
        cand = SioqGpuEncoder(gpu_lib_path=gpu_lib_path, metal_dir=metal_dir)
        if cand.available:
            gpu_enc = cand

    prof_enum = PROFILE_NAME_TO_ENUM[profile]
    rate_q4 = RATE_BPW_TO_Q4[rate]
    max_shard_bytes = max(65536, int(shard_gib * (1024 ** 3)))

    writer = ctypes.c_void_p()
    rc = lib.sioq_writer_open(
        str(out_dir).encode("utf-8"),
        prof_enum,
        ctypes.c_uint64(max_shard_bytes),
        ctypes.byref(writer),
    )
    if rc != SIOQ_OK:
        if gpu_enc is not None:
            gpu_enc.close()
        raise RuntimeError(f"sioq_writer_open failed with status {rc}")
    lib.sioq_writer_set_version(writer, format_version)

    summary_tensors: List[Dict[str, Any]] = []
    try:
        for name, dtype, shape, raw in iter_safetensors(input_path):
            desc = SioqTensorDesc()
            desc.name = name.encode("utf-8")[:127]
            desc.split_k_groups = 4
            desc.num_experts = 1

            is_2d = len(shape) == 2
            rows = int(shape[0]) if len(shape) >= 1 else 1
            cols = int(shape[1]) if len(shape) >= 2 else (int(shape[0]) if len(shape) == 1 else 1)
            if len(shape) == 3:
                desc.num_experts = int(shape[0])
                rows = int(shape[0]) * int(shape[1])
                cols = int(shape[2])
                is_2d = True

            desc.rows = rows
            desc.cols = cols

            data_buf: Any = None
            data_len = 0
            scale_buf: Any = None
            scale_len = 0
            aux_buf: Any = None
            aux_len = 0
            t_info: Dict[str, Any] = {"name": name, "dtype": dtype, "shape": shape}

            # --- Profile P1: Two-Sided Rotated ring128 / open_seg Trellis ---
            if (
                profile == "P1"
                and dtype in ("F32", "F16", "BF16")
                and is_2d
                and rows % 128 == 0
                and cols % 128 == 0
            ):
                w_f32 = bytes_to_f32_array(dtype, raw)
                group_bytes = lib.sioq_ring128_group_bytes(rate_q4)
                striped_bytes = (rows // 32) * (cols // 128) * group_bytes
                tile_count = (rows // 128) * (cols // 128)
                seed_count = rows * (cols // 128)

                out_striped = (ctypes.c_uint8 * striped_bytes)()
                out_scales = (ctypes.c_uint16 * tile_count)()
                out_seeds = (ctypes.c_uint16 * seed_count)() if open_chain else None
                seed_l, seed_r = derive_rot_seeds(name)
                num_e = int(desc.num_experts) if desc.num_experts > 1 else 1
                per_e_rows = rows // num_e if (num_e > 1 and (rows // num_e) % 128 == 0) else rows
                if per_e_rows == rows:
                    num_e = 1
                e_sg_bytes = (per_e_rows // 32) * (cols // 128) * group_bytes
                e_tile_cnt = (per_e_rows // 128) * (cols // 128)
                e_seed_cnt = per_e_rows * (cols // 128)
                e_elems = per_e_rows * cols

                w_base_addr = ctypes.addressof(w_f32)
                st_base_addr = ctypes.addressof(out_striped)
                sc_base_addr = ctypes.addressof(out_scales)
                sd_base_addr = ctypes.addressof(out_seeds) if out_seeds is not None else 0

                h_arr = lookup_hessian_for_tensor(calib, name)
                if h_arr is not None and np is not None and h_arr.ndim == 2 and h_arr.shape == (cols, cols):
                    h_f64 = np.ascontiguousarray(h_arr, dtype=np.float64)
                    cfg = SioqTrellisCfg(
                        rate_q4=rate_q4,
                        state_bits=state_bits,
                        codebook=SIOQ_CB_POP25,
                        open_chain=open_chain,
                        max_closures=3,
                        scale_override=0.0,
                    )
                    hcfg = SioqHessianCfg(damp_ratio=0.01, use_block_ldl=True)
                    w_np_all = np.ctypeslib.as_array(w_f32).reshape(num_e, per_e_rows, cols)
                    tot_sig = 0.0
                    tot_err = 0.0
                    last_hsnr = 0.0
                    for eid in range(num_e):
                        hstats = SioqHessianStats()
                        rc = lib.sioq_hessian_quantize_matrix(
                            ctypes.cast(w_base_addr + eid * e_elems * 4, ctypes.POINTER(ctypes.c_float)),
                            h_f64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                            per_e_rows,
                            cols,
                            ctypes.byref(cfg),
                            ctypes.byref(hcfg),
                            seed_l,
                            seed_r,
                            ctypes.cast(st_base_addr + eid * e_sg_bytes, ctypes.POINTER(ctypes.c_uint8)),
                            ctypes.cast(sc_base_addr + eid * e_tile_cnt * 2, ctypes.POINTER(ctypes.c_uint16)),
                            ctypes.cast(sd_base_addr + eid * e_seed_cnt * 2, ctypes.POINTER(ctypes.c_uint16)) if out_seeds is not None else None,
                            ctypes.byref(hstats),
                        )
                        if rc != SIOQ_OK:
                            raise RuntimeError(f"sioq_hessian_quantize_matrix('{name}') failed: {rc}")
                        sig_e = float(np.sum(w_np_all[eid].astype(np.float64) ** 2))
                        err_e = sig_e / (10.0 ** (hstats.unweighted_snr_db / 10.0)) if hstats.unweighted_snr_db > 0 else 0.0
                        tot_sig += sig_e
                        tot_err += err_e
                        last_hsnr = hstats.hessian_weighted_snr_db
                    agg_snr = 10.0 * math.log10(tot_sig / max(tot_err, 1e-30)) if tot_sig > 0 else 0.0
                    t_info["snr_db"] = round(agg_snr if num_e > 1 else hstats.unweighted_snr_db, 3)
                    t_info["hessian_snr_db"] = round(last_hsnr, 3)
                    t_info["backend"] = "cpu_hessian_ldl"
                elif gpu_enc is not None and state_bits == 12:
                    if num_e == 1:
                        snr_db = gpu_enc.encode_matrix_p1(
                            w_f32,
                            rows,
                            cols,
                            rate_q4,
                            open_chain,
                            SIOQ_CB_POP25,
                            seed_l,
                            seed_r,
                            out_striped,
                            out_scales,
                            out_seeds,
                            compute_snr=True,
                        )
                    else:
                        tot_sig = 0.0
                        tot_err = 0.0
                        for eid in range(num_e):
                            sig_e, err_e = gpu_enc.encode_matrix_p1_slice(
                                ctypes.cast(w_base_addr + eid * e_elems * 4, ctypes.POINTER(ctypes.c_float)),
                                per_e_rows,
                                cols,
                                per_e_rows,
                                0,
                                rate_q4,
                                open_chain,
                                SIOQ_CB_POP25,
                                seed_l,
                                seed_r,
                                ctypes.cast(st_base_addr + eid * e_sg_bytes, ctypes.POINTER(ctypes.c_uint8)),
                                ctypes.cast(sc_base_addr + eid * e_tile_cnt * 2, ctypes.POINTER(ctypes.c_uint16)),
                                ctypes.cast(sd_base_addr + eid * e_seed_cnt * 2, ctypes.POINTER(ctypes.c_uint16)) if out_seeds is not None else None,
                                compute_snr=True,
                            )
                            tot_sig += sig_e
                            tot_err += err_e
                        snr_db = 10.0 * math.log10(tot_sig / max(tot_err, 1e-30)) if tot_sig > 0 else 0.0
                    t_info["snr_db"] = round(snr_db, 3)
                    t_info["closed_rings"] = rows * (cols // 128)
                    t_info["total_rings"] = rows * (cols // 128)
                    t_info["backend"] = "metal_gpu"
                else:
                    cfg = SioqTrellisCfg(
                        rate_q4=rate_q4,
                        state_bits=state_bits,
                        codebook=SIOQ_CB_POP25,
                        open_chain=open_chain,
                        max_closures=3,
                        scale_override=0.0,
                    )
                    tot_closed = 0
                    tot_rings = 0
                    tot_mse_sum = 0.0
                    tot_sig = 0.0
                    for eid in range(num_e):
                        stats = SioqTrellisStats()
                        rc = lib.sioq_trellis_encode_matrix(
                            ctypes.cast(w_base_addr + eid * e_elems * 4, ctypes.POINTER(ctypes.c_float)),
                            per_e_rows,
                            cols,
                            ctypes.byref(cfg),
                            seed_l,
                            seed_r,
                            ctypes.cast(st_base_addr + eid * e_sg_bytes, ctypes.POINTER(ctypes.c_uint8)),
                            ctypes.cast(sc_base_addr + eid * e_tile_cnt * 2, ctypes.POINTER(ctypes.c_uint16)),
                            ctypes.cast(sd_base_addr + eid * e_seed_cnt * 2, ctypes.POINTER(ctypes.c_uint16)) if out_seeds is not None else None,
                            ctypes.byref(stats),
                        )
                        if rc != SIOQ_OK:
                            raise RuntimeError(f"sioq_trellis_encode_matrix('{name}') failed: {rc}")
                        tot_closed += stats.closed_rings
                        tot_rings += stats.total_rings
                        tot_mse_sum += stats.mse * float(e_elems)
                        if num_e > 1 and np is not None:
                            w_np_e = np.ctypeslib.as_array(w_f32)[eid * e_elems : (eid + 1) * e_elems]
                            tot_sig += float(np.sum(w_np_e.astype(np.float64) ** 2))
                    agg_snr = (
                        10.0 * math.log10(tot_sig / max(tot_mse_sum, 1e-30))
                        if (num_e > 1 and tot_sig > 0)
                        else stats.snr_db
                    )
                    t_info["snr_db"] = round(agg_snr, 3)
                    t_info["closed_rings"] = tot_closed
                    t_info["total_rings"] = tot_rings
                    t_info["backend"] = "cpu"

                if open_chain:
                    raise ValueError(
                        "open_chain / SIOQ_TIER_TRELLIS_OPEN_SEG was removed; use closed ring128 (SIOQ_TIER_TRELLIS_I8)."
                    )
                desc.tier = SIOQ_TIER_TRELLIS_I8
                desc.act_mode = SIOQ_ACT_FP16
                desc.rotation = SIOQ_ROT_H128
                desc.scale_mode = SIOQ_SCALE_TILE128_FP16
                desc.codebook = SIOQ_CB_POP25
                desc.rate_q4 = rate_q4
                desc.state_bits = state_bits
                desc.rot_seed_left = seed_l
                desc.rot_seed_right = seed_r

                data_buf, data_len = out_striped, striped_bytes
                scale_buf, scale_len = out_scales, tile_count * 2

                t_info["tier"] = "TRELLIS_RING128"

            # --- Profile L0: UE8M0 Top-3 Popcount Scale Packing ---
            elif (
                profile == "L0"
                and dtype in ("U8", "F8_E8M0")
                and any(tok in name.lower() for tok in ("scale", "e8m0", "ue8m0"))
            ):
                packed_blob, packed_sz, is_raw, d3 = _pack_ue8m0_bytes(lib, raw)
                t_info["tier"] = "UE8M0_TOP3_PACK"
                t_info["raw_bytes"] = len(raw)
                t_info["packed_bytes"] = packed_sz
                t_info["is_raw_fallback"] = is_raw
                t_info["dict"] = d3

                desc.tier = SIOQ_TIER_MXFP4
                desc.act_mode = SIOQ_ACT_FP16
                # Always emit SIOQ_SCALE_UE8M0_TOP3_PACK because packed_blob carries the 4-byte
                # [d0, d1, d2, is_raw] header consumed by ue8m0ParseHeader / ue8m0DecodeBlob.
                desc.scale_mode = SIOQ_SCALE_UE8M0_TOP3_PACK
                data_buf = ctypes.create_string_buffer(packed_blob, len(packed_blob))
                data_len = len(packed_blob)

            # --- Profile L0: Row-Framed tANS Engram Compression ---
            elif (
                profile == "L0"
                and dtype in ("U8", "F8_E4M3")
                and "engram" in name.lower()
                and len(raw) >= 256
                and (len(raw) % 256 == 0)
            ):
                row_len = 256
                num_rows = len(raw) // row_len
                in_arr = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
                model = SioqTansModel()
                rc = lib.sioq_tans_build_model(in_arr, len(raw), ctypes.byref(model))
                if rc != SIOQ_OK:
                    raise RuntimeError(f"sioq_tans_build_model('{name}') failed: {rc}")
                table = SioqTansTable()
                rc = lib.sioq_tans_encode_rows(
                    in_arr, num_rows, row_len, ctypes.byref(model), ctypes.byref(table)
                )
                if rc != SIOQ_OK:
                    raise RuntimeError(f"sioq_tans_encode_rows('{name}') failed: {rc}")
                try:
                    tans_blob = serialize_tans_blob(table)
                    tot_b = lib.sioq_tans_total_bytes(ctypes.byref(table))
                    t_info["tier"] = "ENGRAM_TANS_FP8"
                    t_info["raw_bytes"] = len(raw)
                    t_info["tans_total_bytes"] = int(tot_b)
                finally:
                    lib.sioq_tans_free(ctypes.byref(table))

                desc.tier = SIOQ_TIER_ENGRAM_TANS_FP8
                desc.act_mode = SIOQ_ACT_FP16
                data_buf = ctypes.create_string_buffer(tans_blob, len(tans_blob))
                data_len = len(tans_blob)
                aux_buf = None
                aux_len = 0

            # --- Passthrough Native Lossless Tensor ---
            else:
                tier_map = {
                    "BF16": SIOQ_TIER_NATIVE_BF16,
                    "F16": SIOQ_TIER_NATIVE_FP16,
                    "F32": SIOQ_TIER_NATIVE_FP32,
                    "F8_E4M3": SIOQ_TIER_FP8_E4M3,
                    "U8": SIOQ_TIER_MXFP4,
                    "I8": SIOQ_TIER_MXFP4,
                }
                desc.tier = tier_map.get(dtype, SIOQ_TIER_NATIVE_FP32)
                desc.act_mode = SIOQ_ACT_BF16 if dtype == "BF16" else SIOQ_ACT_FP16
                desc.rotation = SIOQ_ROT_NONE
                desc.scale_mode = SIOQ_SCALE_NONE
                data_buf = ctypes.create_string_buffer(raw, len(raw))
                data_len = len(raw)
                t_info["tier"] = f"NATIVE_{dtype}"

            rc = lib.sioq_writer_add_tensor(
                writer,
                ctypes.byref(desc),
                ctypes.cast(data_buf, ctypes.c_void_p) if data_buf is not None else None,
                data_len,
                ctypes.cast(scale_buf, ctypes.c_void_p) if scale_buf is not None else None,
                scale_len,
                ctypes.cast(aux_buf, ctypes.c_void_p) if aux_buf is not None else None,
                aux_len,
            )
            if rc != SIOQ_OK:
                raise RuntimeError(f"sioq_writer_add_tensor('{name}') failed: {rc}")

            t_info["data_bytes"] = data_len
            t_info["scale_bytes"] = scale_len
            t_info["aux_bytes"] = aux_len
            summary_tensors.append(t_info)
            if not quiet:
                extra = f" snr={t_info['snr_db']:.2f} dB" if "snr_db" in t_info else ""
                print(
                    f"  [+] {name:<44} {str(shape):<16} -> {t_info['tier']:<18} "
                    f"({data_len + scale_len + aux_len:,} B){extra}"
                )

        rc = lib.sioq_writer_finalize(writer)
        if rc != SIOQ_OK:
            raise RuntimeError(f"sioq_writer_finalize failed: {rc}")
    finally:
        lib.sioq_writer_close(writer)
        if gpu_enc is not None:
            gpu_enc.close()

    result: Dict[str, Any] = {
        "output_dir": str(out_dir),
        "profile": profile,
        "rate": rate,
        "state_bits": state_bits,
        "open_chain": open_chain,
        "gpu_used": gpu_enc is not None,
        "tensors": summary_tensors,
        "verified": False,
        "shard_count": 0,
    }

    if verify:
        v_info = verify_sioq_container(out_dir, lib_path=lib_path)
        result["verified"] = True
        result["shard_count"] = v_info["shard_count"]
        result["verified_tensor_count"] = v_info["tensor_count"]
        if not quiet:
            print(
                f"  [OK] Verified CRC32C across {v_info['tensor_count']} tensors "
                f"in {v_info['shard_count']} shard(s) at {out_dir}"
            )

    return result


# =============================================================================
# 5. Production Hybrid Converters (GLM-5.3-Flash & DeepSeek-V4.1-Flash)
# =============================================================================

def _encode_stacked_p1_bank(
    lib: ctypes.CDLL,
    gpu_enc: Optional[SioqGpuEncoder],
    expert_chunks_iter: Iterator[Tuple[int, int, Any]],
    num_experts: int,
    out_dim: int,
    in_dim: int,
    out_name: str,
    rate_q4: int,
    state_bits: int,
    open_chain: bool,
    calib: Optional[Dict[str, Any]] = None,
    alt_hessian_keys: Sequence[str] = (),
) -> Tuple[SioqTensorDesc, Any, int, Any, int, Any, int, Dict[str, Any]]:
    """
    Streams expert chunks (e0, e1, W_chunk_f32 [chunk_E, out_dim, in_dim]) into a
    single contiguous stacked SIOQ P1 tensor [num_experts * out_dim, in_dim]
    with bit-exact signs_left alignment and low peak RAM.
    """
    nplib = _require_numpy("stacked P1 MoE conversion")
    total_rows = num_experts * out_dim
    tc_count = in_dim // 128
    group_bytes = int(lib.sioq_ring128_group_bytes(rate_q4))
    striped_bytes = (total_rows // 32) * tc_count * group_bytes
    tile_count = (total_rows // 128) * tc_count
    seed_count = total_rows * tc_count

    out_striped = nplib.empty(striped_bytes, dtype=nplib.uint8)
    out_scales = nplib.empty(tile_count, dtype=nplib.uint16)
    out_seeds = nplib.empty(seed_count, dtype=nplib.uint16) if open_chain else None
    seed_l, seed_r = derive_rot_seeds(out_name)

    h_arr = lookup_hessian_for_tensor(calib, out_name, alt_keys=alt_hessian_keys)
    h_full_f64: Any = None
    if h_arr is not None:
        if h_arr.ndim == 2 and h_arr.shape == (in_dim, in_dim):
            h_full_f64 = nplib.ascontiguousarray(h_arr, dtype=nplib.float64)
        elif h_arr.ndim == 1 and h_arr.shape == (in_dim,):
            # Diagonal Hessian -> construct damped diagonal [K, K] for exact LDL path
            h_full_f64 = nplib.diag(h_arr.astype(nplib.float64))

    total_sig = 0.0
    total_err = 0.0
    backend = "metal_gpu" if (gpu_enc is not None and state_bits == 12 and h_full_f64 is None) else "cpu"
    t0 = time.perf_counter()

    for e0, e1, w_chunk in expert_chunks_iter:
        chunk_e = e1 - e0
        chunk_rows = chunk_e * out_dim
        row_off = e0 * out_dim
        w_c = nplib.ascontiguousarray(w_chunk.reshape(chunk_rows, in_dim), dtype=nplib.float32)

        sg_off_b = (row_off // 32) * tc_count * group_bytes
        tile_off = (row_off // 128) * tc_count
        seed_off = row_off * tc_count

        st_ptr = out_striped[sg_off_b:].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        sc_ptr = out_scales[tile_off:].ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
        sd_ptr = (
            out_seeds[seed_off:].ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
            if out_seeds is not None
            else None
        )

        if h_full_f64 is not None:
            backend = "cpu_hessian_ldl"
            cfg = SioqTrellisCfg(
                rate_q4=rate_q4,
                state_bits=state_bits,
                codebook=SIOQ_CB_POP25,
                open_chain=open_chain,
                max_closures=3,
                scale_override=0.0,
            )
            hcfg = SioqHessianCfg(damp_ratio=0.01, use_block_ldl=True)
            # Encode each expert independently with rows=out_dim so every expert uses
            # identical per-expert signs_left[0..out_dim-1] matching GPU/C++ runtime un-rotation.
            e_sg_bytes = (out_dim // 32) * tc_count * group_bytes
            e_tile_cnt = (out_dim // 128) * tc_count
            e_seed_cnt = out_dim * tc_count
            for le in range(chunk_e):
                ew = nplib.ascontiguousarray(w_chunk[le], dtype=nplib.float32)
                e_st_ptr = out_striped[sg_off_b + le * e_sg_bytes :].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
                e_sc_ptr = out_scales[tile_off + le * e_tile_cnt :].ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
                e_sd_ptr = (
                    out_seeds[seed_off + le * e_seed_cnt :].ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
                    if out_seeds is not None
                    else None
                )
                hstats = SioqHessianStats()
                rc = lib.sioq_hessian_quantize_matrix(
                    ew.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    h_full_f64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    out_dim,
                    in_dim,
                    ctypes.byref(cfg),
                    ctypes.byref(hcfg),
                    seed_l,
                    seed_r,
                    e_st_ptr,
                    e_sc_ptr,
                    e_sd_ptr,
                    ctypes.byref(hstats),
                )
                if rc != SIOQ_OK:
                    raise RuntimeError(f"sioq_hessian_quantize_matrix failed on {out_name}[{e0 + le}]: {rc}")
                sig_c = float(nplib.sum(ew.astype(nplib.float64) ** 2))
                err_c = sig_c / (10.0 ** (hstats.unweighted_snr_db / 10.0)) if hstats.unweighted_snr_db > 0 else 0.0
                total_sig += sig_c
                total_err += err_c
        elif gpu_enc is not None and state_bits == 12:
            # Every expert in a stacked MoE bank shares the same per-expert output sign vector
            # signs_left[0..out_dim-1] (and input signs_right[0..in_dim-1]), matching TensorFold-sioq
            # and mlx-serve-sioq runtime FWHT-128 un-rotation bit-for-bit!
            e_sg_bytes = (out_dim // 32) * tc_count * group_bytes
            e_tile_cnt = (out_dim // 128) * tc_count
            e_seed_cnt = out_dim * tc_count
            for le in range(chunk_e):
                ew = nplib.ascontiguousarray(w_chunk[le], dtype=nplib.float32)
                e_st_ptr = out_striped[sg_off_b + le * e_sg_bytes :].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
                e_sc_ptr = out_scales[tile_off + le * e_tile_cnt :].ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
                e_sd_ptr = (
                    out_seeds[seed_off + le * e_seed_cnt :].ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
                    if out_seeds is not None
                    else None
                )
                sig_c, err_c = gpu_enc.encode_matrix_p1_slice(
                    ew.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    out_dim,
                    in_dim,
                    out_dim,
                    0,
                    rate_q4,
                    open_chain,
                    SIOQ_CB_POP25,
                    seed_l,
                    seed_r,
                    e_st_ptr,
                    e_sc_ptr,
                    e_sd_ptr,
                    compute_snr=True,
                )
                total_sig += sig_c
                total_err += err_c
        else:
            cfg = SioqTrellisCfg(
                rate_q4=rate_q4,
                state_bits=state_bits,
                codebook=SIOQ_CB_POP25,
                open_chain=open_chain,
                max_closures=3,
                scale_override=0.0,
            )
            e_sg_bytes = (out_dim // 32) * tc_count * group_bytes
            e_tile_cnt = (out_dim // 128) * tc_count
            e_seed_cnt = out_dim * tc_count
            for le in range(chunk_e):
                ew = nplib.ascontiguousarray(w_chunk[le], dtype=nplib.float32)
                e_st_ptr = out_striped[sg_off_b + le * e_sg_bytes :].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
                e_sc_ptr = out_scales[tile_off + le * e_tile_cnt :].ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
                e_sd_ptr = (
                    out_seeds[seed_off + le * e_seed_cnt :].ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
                    if out_seeds is not None
                    else None
                )
                stats = SioqTrellisStats()
                rc = lib.sioq_trellis_encode_matrix(
                    ew.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    out_dim,
                    in_dim,
                    ctypes.byref(cfg),
                    seed_l,
                    seed_r,
                    e_st_ptr,
                    e_sc_ptr,
                    e_sd_ptr,
                    ctypes.byref(stats),
                )
                if rc != SIOQ_OK:
                    raise RuntimeError(f"sioq_trellis_encode_matrix failed on {out_name}: {rc}")
                sig_c = float(nplib.sum(ew.astype(nplib.float64) ** 2))
                err_c = stats.mse * float(out_dim * in_dim)
                total_sig += sig_c
                total_err += err_c

    elapsed = time.perf_counter() - t0
    snr_db = 10.0 * math.log10(total_sig / total_err) if (total_sig > 0 and total_err > 1e-30) else 0.0

    if open_chain:
        raise ValueError(
            "open_chain / SIOQ_TIER_TRELLIS_OPEN_SEG was removed; use closed ring128 (SIOQ_TIER_TRELLIS_I8)."
        )
    desc = SioqTensorDesc()
    desc.name = out_name.encode("utf-8")[:127]
    desc.tier = SIOQ_TIER_TRELLIS_I8
    desc.act_mode = SIOQ_ACT_FP16
    desc.rotation = SIOQ_ROT_H128
    desc.scale_mode = SIOQ_SCALE_TILE128_FP16
    desc.codebook = SIOQ_CB_POP25
    desc.rate_q4 = rate_q4
    desc.state_bits = state_bits
    desc.rows = total_rows
    desc.cols = in_dim
    desc.num_experts = num_experts
    desc.split_k_groups = 4
    desc.rot_seed_left = seed_l
    desc.rot_seed_right = seed_r

    info = {
        "name": out_name,
        "num_experts": num_experts,
        "shape": [num_experts, out_dim, in_dim],
        "tier": "TRELLIS_RING128",
        "rate_q4": rate_q4,
        "snr_db": round(snr_db, 3),
        "elapsed_s": round(elapsed, 3),
        "msteps_per_s": round((total_rows * in_dim) / max(1e-9, elapsed) / 1e6, 2),
        "backend": backend,
        "data_bytes": striped_bytes,
        "scale_bytes": tile_count * 2,
        "aux_bytes": (seed_count * 2) if open_chain else 0,
    }
    return (
        desc,
        out_striped,
        striped_bytes,
        out_scales,
        tile_count * 2,
        out_seeds,
        (seed_count * 2) if open_chain else 0,
        info,
    )


def _resolve_glm53_quant_params(cfg: Dict[str, Any], layer_idx: int, proj: str) -> Tuple[int, int]:
    qcfg = cfg.get("quantization", {})
    default_bits = int(qcfg.get("bits", 4))
    default_gs = int(qcfg.get("group_size", 64))
    candidates = [
        f"model.language_model.layers.{layer_idx}.mlp.switch_mlp.{proj}",
        f"language_model.model.layers.{layer_idx}.mlp.switch_mlp.{proj}",
        f"model.language_model.layers.{layer_idx}.mlp.switch_mlp",
        f"language_model.model.layers.{layer_idx}.mlp.switch_mlp",
        f"model.language_model.layers.{layer_idx}.mlp.experts.{proj}",
        f"language_model.model.layers.{layer_idx}.mlp.experts.{proj}",
    ]
    for key in candidates:
        sub = qcfg.get(key)
        if isinstance(sub, dict):
            return int(sub.get("bits", default_bits)), int(sub.get("group_size", default_gs))
    return default_bits, default_gs


def convert_glm53_hybrid(
    input_dir: Union[str, Path],
    output_dir: Union[str, Path],
    rate: float = 3.00,
    state_bits: int = 12,
    open_chain: bool = False,
    layers_spec: Optional[str] = None,
    shard_gib: float = 16.0,
    expert_chunk: int = 32,
    verify: bool = True,
    lib_path: Optional[Union[str, Path]] = None,
    gpu_lib_path: Optional[Union[str, Path]] = None,
    metal_dir: Optional[Union[str, Path]] = None,
    use_gpu: Optional[bool] = None,
    calib_hessian: Optional[Union[str, Path]] = None,
    quiet: bool = False,
) -> Dict[str, Any]:
    """
    Production GLM-5.3-Flash hybrid converter (`--mode glm53-hybrid`):
      - Reads MLX affine switch_mlp experts (`model.language_model.layers.{L}.mlp.switch_mlp.{gate_proj,up_proj,down_proj}`)
      - Emits `.sioq` tensors named `model.language_model.layers.{L}.mlp.experts.{gate_proj,up_proj,down_proj}`
      - Symlinks untouched non-expert safetensors + tokenizer/config files
      - Writes filtered `model.safetensors.index.json` (removing converted MoE shards)
      - Updates `config.json` with `"sioq"` metadata while preserving non-expert `"quantization"`
    """
    _require_numpy("--mode glm53-hybrid")
    if rate not in RATE_BPW_TO_Q4:
        raise ValueError(f"Unsupported rate {rate}")

    in_dir = Path(input_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg_path = in_dir / "config.json"
    idx_path = in_dir / "model.safetensors.index.json"
    cfg_json: Dict[str, Any] = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    idx_json: Dict[str, Any] = json.loads(idx_path.read_text()) if idx_path.exists() else {}
    weight_map: Dict[str, str] = dict(idx_json.get("weight_map", {}))

    # Discover all switch_mlp MoE layers (supports both model.language_model.* and language_model.model.* prefixes
    # as well as either moe_layer_XX.safetensors or multi-shard model-XXXXX.safetensors layouts)
    layer_proj_src: Dict[Tuple[int, str], Tuple[Path, str]] = {}
    pat_moe = re.compile(r"^((?:model\.language_model|language_model\.model|model)\.layers\.(\d+)\.mlp\.switch_mlp\.(gate_proj|up_proj|down_proj))\.weight$")
    for k, fn in weight_map.items():
        m = pat_moe.match(k)
        if m:
            layer_proj_src[(int(m.group(2)), m.group(3))] = (in_dir / fn, m.group(1))
    if not layer_proj_src:
        for sf in sorted(in_dir.glob("moe_layer_*.safetensors")):
            _, hdr = read_safetensors_header(sf)
            for k in hdr.keys():
                m = pat_moe.match(k)
                if m:
                    layer_proj_src[(int(m.group(2)), m.group(3))] = (sf, m.group(1))

    all_layers = sorted({l for (l, _) in layer_proj_src.keys()})
    if not all_layers:
        raise FileNotFoundError(f"No GLM-5.3-Flash switch_mlp expert layers found in {in_dir}")

    selected_layers = parse_layer_spec(layers_spec, all_layers)
    if not selected_layers:
        raise ValueError(f"No layers matched --layers '{layers_spec}'")

    lib = load_libsioq(lib_path)
    calib = load_calib_hessian(calib_hessian)
    rate_q4 = RATE_BPW_TO_Q4[rate]
    max_shard_bytes = max(65536, int(shard_gib * (1024 ** 3)))

    gpu_enc: Optional[SioqGpuEncoder] = None
    if state_bits == 12 and should_use_gpu(use_gpu, gpu_lib_path):
        cand = SioqGpuEncoder(gpu_lib_path=gpu_lib_path, metal_dir=metal_dir)
        if cand.available:
            gpu_enc = cand

    writer = ctypes.c_void_p()
    rc = lib.sioq_writer_open(
        str(out_dir).encode("utf-8"),
        SIOQ_PROFILE_P1_TRELLIS,
        ctypes.c_uint64(max_shard_bytes),
        ctypes.byref(writer),
    )
    if rc != SIOQ_OK:
        if gpu_enc is not None:
            gpu_enc.close()
        raise RuntimeError(f"sioq_writer_open failed: {rc}")

    t_start = time.perf_counter()
    summary_tensors: List[Dict[str, Any]] = []
    converted_sf_names: Set[str] = set()
    converted_keys: Set[str] = set()
    num_experts_seen = 0

    try:
        sf_header_cache: Dict[Path, Tuple[int, Dict[str, Any]]] = {}
        for layer_idx in selected_layers:
            for proj in ("gate_proj", "up_proj", "down_proj"):
                if (layer_idx, proj) not in layer_proj_src:
                    raise KeyError(f"Missing layer {layer_idx} {proj} in {in_dir}")
                sf_path, prefix = layer_proj_src[(layer_idx, proj)]
                converted_sf_names.add(sf_path.name)
                if sf_path not in sf_header_cache:
                    sf_header_cache[sf_path] = read_safetensors_header(sf_path)
                data_base, header = sf_header_cache[sf_path]
                with open(sf_path, "rb") as f:
                    k_w, k_s, k_b = f"{prefix}.weight", f"{prefix}.scales", f"{prefix}.biases"
                    if k_w not in header:
                        raise KeyError(f"Missing '{k_w}' in {sf_path}")
                    converted_keys.update((k_w, k_s, k_b))

                    meta_w, meta_s, meta_b = header[k_w], header[k_s], header[k_b]
                    w_shape = [int(d) for d in meta_w["shape"]]
                    s_shape = [int(d) for d in meta_s["shape"]]
                    bits, gs = _resolve_glm53_quant_params(cfg_json, layer_idx, proj)
                    num_e, out_dim, in_packed = w_shape
                    num_experts_seen = num_e
                    in_dim = (in_packed * 32) // bits

                    w_off0 = data_base + meta_w["data_offsets"][0]
                    s_off0 = data_base + meta_s["data_offsets"][0]
                    b_off0 = data_base + meta_b["data_offsets"][0]
                    w_stride_e = out_dim * in_packed * DTYPE_ITEMSIZE[meta_w["dtype"]]
                    s_stride_e = s_shape[1] * s_shape[2] * DTYPE_ITEMSIZE[meta_s["dtype"]]
                    b_stride_e = s_shape[1] * s_shape[2] * DTYPE_ITEMSIZE[meta_b["dtype"]]

                    def _chunk_iter(
                        fh=f,
                        ne=num_e,
                        od=out_dim,
                        ip=in_packed,
                        ss1=s_shape[1],
                        ss2=s_shape[2],
                        wo=w_off0,
                        so=s_off0,
                        bo=b_off0,
                        ws=w_stride_e,
                        ss=s_stride_e,
                        bs=b_stride_e,
                        b_bits=bits,
                        b_gs=gs,
                        s_dt=meta_s["dtype"],
                        b_dt=meta_b["dtype"],
                    ) -> Iterator[Tuple[int, int, Any]]:
                        step = max(1, expert_chunk)
                        for e0 in range(0, ne, step):
                            e1 = min(ne, e0 + step)
                            ce = e1 - e0
                            fh.seek(wo + e0 * ws)
                            rw = fh.read(ce * ws)
                            fh.seek(so + e0 * ss)
                            rs = fh.read(ce * ss)
                            fh.seek(bo + e0 * bs)
                            rb = fh.read(ce * bs)
                            w_f32 = dequant_mlx_affine(
                                rw, [ce, od, ip], rs, [ce, ss1, ss2], rb,
                                bits=b_bits, group_size=b_gs, scale_dtype=s_dt, bias_dtype=b_dt,
                            )
                            yield e0, e1, w_f32

                    out_name = f"model.language_model.layers.{layer_idx}.mlp.experts.{proj}"
                    desc, d_arr, d_len, s_arr, s_len, a_arr, a_len, t_info = _encode_stacked_p1_bank(
                        lib,
                        gpu_enc,
                        _chunk_iter(),
                        num_e,
                        out_dim,
                        in_dim,
                        out_name,
                        rate_q4,
                        state_bits,
                        open_chain,
                        calib=calib,
                        alt_hessian_keys=(f"layers.{layer_idx}.mlp.experts.{proj}", f"L{layer_idx}.{proj}"),
                    )
                    rc = lib.sioq_writer_add_tensor(
                        writer,
                        ctypes.byref(desc),
                        d_arr.ctypes.data_as(ctypes.c_void_p),
                        d_len,
                        s_arr.ctypes.data_as(ctypes.c_void_p),
                        s_len,
                        a_arr.ctypes.data_as(ctypes.c_void_p) if a_arr is not None else None,
                        a_len,
                    )
                    if rc != SIOQ_OK:
                        raise RuntimeError(f"sioq_writer_add_tensor('{out_name}') failed: {rc}")

                    summary_tensors.append(t_info)
                    if not quiet:
                        print(
                            f"  [+] {out_name:<56} [{num_e}x{out_dim}x{in_dim}] -> "
                            f"{t_info['tier']} ({t_info['backend']}) snr={t_info['snr_db']:.2f} dB "
                            f"time={t_info['elapsed_s']:.2f}s ({t_info['msteps_per_s']:.1f} Msteps/s)"
                        )

        rc = lib.sioq_writer_finalize(writer)
        if rc != SIOQ_OK:
            raise RuntimeError(f"sioq_writer_finalize failed: {rc}")
    finally:
        lib.sioq_writer_close(writer)
        if gpu_enc is not None:
            gpu_enc.close()

    # Write filtered model.safetensors.index.json (remove converted expert keys; keep shards that still hold non-experts)
    needed_sf_names: Set[str] = set()
    if idx_json:
        filtered_wm = {
            k: v
            for k, v in weight_map.items()
            if k not in converted_keys
        }
        needed_sf_names = set(filtered_wm.values())
        new_idx = dict(idx_json)
        new_idx["weight_map"] = filtered_wm
        (out_dir / "model.safetensors.index.json").write_text(json.dumps(new_idx, indent=2) + "\n")

    # Symlink untouched non-expert safetensors + tokenizer/aux files
    for item in sorted(in_dir.iterdir()):
        if item.name in ("config.json", "model.safetensors.index.json") or item.name.startswith("."):
            continue
        if item.name in converted_sf_names and item.name not in needed_sf_names:
            continue
        _safe_symlink(item, out_dir / item.name)

    # Update config.json preserving existing non-expert `quantization` block
    if cfg_json:
        new_cfg = dict(cfg_json)
        new_cfg["sioq"] = {
            "mode": "sioq",
            "version": 5,
            "profile": "P1",
            "model_mode": "glm53-hybrid",
            "rate_q4": rate_q4,
            "rate_bpw": rate,
            "state_bits": state_bits,
            "open_chain": open_chain,
            "rotation": "fwht128_2d_signs",
            "codebook": "pop25",
            "shard_gib": shard_gib,
            "num_experts": num_experts_seen,
            "converted_layers": selected_layers,
            "tensor_pattern": "model.language_model.layers.{L}.mlp.experts.{proj}",
        }
        (out_dir / "config.json").write_text(json.dumps(new_cfg, indent=2) + "\n")

    total_elapsed = time.perf_counter() - t_start
    result: Dict[str, Any] = {
        "mode": "glm53-hybrid",
        "output_dir": str(out_dir),
        "layers": selected_layers,
        "rate": rate,
        "open_chain": open_chain,
        "gpu_used": gpu_enc is not None,
        "elapsed_s": round(total_elapsed, 3),
        "tensors": summary_tensors,
        "verified": False,
        "shard_count": 0,
    }
    if verify:
        v_info = verify_sioq_container(out_dir, lib_path=lib_path)
        result["verified"] = True
        result["shard_count"] = v_info["shard_count"]
        result["verified_tensor_count"] = v_info["tensor_count"]
        if not quiet:
            print(
                f"  [OK] GLM-5.3-Flash hybrid pack verified: {v_info['tensor_count']} tensors "
                f"in {v_info['shard_count']} shard(s), total={total_elapsed:.2f}s (CRC32C PASS)"
            )
    return result


def _dsv41_collect_expert_groups(
    weight_map: Dict[str, str],
) -> Tuple[Dict[int, List[int]], Dict[int, List[int]]]:
    """Discovers layer & MTP expert IDs in DeepSeek-V4.1-Flash weight_map."""
    layer_exps: Dict[int, Set[int]] = {}
    mtp_exps: Dict[int, Set[int]] = {}
    pat_l = re.compile(r"^layers\.(\d+)\.ffn\.experts\.(\d+)\.w1\.weight$")
    pat_m = re.compile(r"^mtp\.(\d+)\.ffn\.experts\.(\d+)\.w1\.weight$")
    for k in weight_map:
        ml = pat_l.match(k)
        if ml:
            layer_exps.setdefault(int(ml.group(1)), set()).add(int(ml.group(2)))
            continue
        mm = pat_m.match(k)
        if mm:
            mtp_exps.setdefault(int(mm.group(1)), set()).add(int(mm.group(2)))
    return (
        {k: sorted(v) for k, v in sorted(layer_exps.items())},
        {k: sorted(v) for k, v in sorted(mtp_exps.items())},
    )


def _dsv41_pack_l0_expert_bank(
    lib: ctypes.CDLL,
    writer: ctypes.c_void_p,
    in_dir: Path,
    weight_map: Dict[str, str],
    header_cache: Dict[str, Tuple[int, Dict[str, Any]]],
    prefix_root: str,  # "layers.0" or "mtp.0"
    expert_ids: Sequence[int],
    converted_keys: Set[str],
    quiet: bool = False,
) -> List[Dict[str, Any]]:
    """Losslessly packs all experts of `prefix_root.ffn.experts.{e}.{w1,w3,w2}` into L0 `.sioq`."""
    infos: List[Dict[str, Any]] = []
    num_e = len(expert_ids)

    def _get_hdr(fn: str) -> Tuple[int, Dict[str, Any]]:
        if fn not in header_cache:
            header_cache[fn] = read_safetensors_header(in_dir / fn)
        return header_cache[fn]

    for proj in ("w1", "w3", "w2"):
        t0 = time.perf_counter()
        w_parts: List[bytes] = []
        s_parts: List[bytes] = []
        out_dim = 0
        in_dim = 0

        # Group open file handle across consecutive experts in the same shard
        cur_fn: Optional[str] = None
        cur_fh: Any = None
        try:
            for e in expert_ids:
                kw = f"{prefix_root}.ffn.experts.{e}.{proj}.weight"
                ks = f"{prefix_root}.ffn.experts.{e}.{proj}.scale"
                converted_keys.add(kw)
                converted_keys.add(ks)

                fn_w = weight_map[kw]
                if fn_w != cur_fn:
                    if cur_fh is not None:
                        cur_fh.close()
                    cur_fn = fn_w
                    cur_fh = open(in_dir / fn_w, "rb")
                base_w, hdr_w = _get_hdr(fn_w)
                mw = hdr_w[kw]
                out_dim = int(mw["shape"][0])
                in_dim = int(mw["shape"][1]) * 2
                st_w, en_w = mw["data_offsets"]
                cur_fh.seek(base_w + st_w)
                w_parts.append(cur_fh.read(en_w - st_w))

                fn_s = weight_map[ks]
                if fn_s != cur_fn:
                    cur_fh.close()
                    cur_fn = fn_s
                    cur_fh = open(in_dir / fn_s, "rb")
                base_s, hdr_s = _get_hdr(fn_s)
                ms = hdr_s[ks]
                st_s, en_s = ms["data_offsets"]
                cur_fh.seek(base_s + st_s)
                s_parts.append(cur_fh.read(en_s - st_s))
        finally:
            if cur_fh is not None:
                cur_fh.close()

        raw_w = b"".join(w_parts)
        raw_s = b"".join(s_parts)
        del w_parts, s_parts

        packed_s_blob, packed_sz, is_raw, d3 = _pack_ue8m0_bytes(lib, raw_s)
        out_name = f"{prefix_root}.ffn.experts.{proj}"

        desc = SioqTensorDesc()
        desc.name = out_name.encode("utf-8")[:127]
        desc.tier = SIOQ_TIER_MXFP4
        desc.act_mode = SIOQ_ACT_FP16
        desc.rotation = SIOQ_ROT_NONE
        desc.scale_mode = SIOQ_SCALE_UE8M0_TOP3_PACK
        desc.codebook = 0
        desc.rate_q4 = 16
        desc.state_bits = 0
        desc.rows = num_e * out_dim
        desc.cols = in_dim
        desc.num_experts = num_e
        desc.split_k_groups = 4
        desc.reserved[0] = 1  # row-major [E, N, K/2] MXFP4 layout (matches mlx-serve & TensorFold flag_row_major_fp4)

        w_buf = ctypes.create_string_buffer(raw_w, len(raw_w))
        s_buf = ctypes.create_string_buffer(packed_s_blob, len(packed_s_blob))
        rc = lib.sioq_writer_add_tensor(
            writer,
            ctypes.byref(desc),
            ctypes.cast(w_buf, ctypes.c_void_p),
            len(raw_w),
            ctypes.cast(s_buf, ctypes.c_void_p),
            len(packed_s_blob),
            None,
            0,
        )
        if rc != SIOQ_OK:
            raise RuntimeError(f"sioq_writer_add_tensor('{out_name}') failed: {rc}")

        elapsed = time.perf_counter() - t0
        ratio = 100.0 * packed_sz / max(1, len(raw_s))
        info = {
            "name": out_name,
            "num_experts": num_e,
            "shape": [num_e, out_dim, in_dim],
            "tier": "L0_MXFP4_UE8M0_PACK",
            "data_bytes": len(raw_w),
            "scale_raw_bytes": len(raw_s),
            "scale_packed_bytes": len(packed_s_blob),
            "scale_ratio_pct": round(ratio, 2),
            "dict": d3,
            "elapsed_s": round(elapsed, 3),
        }
        infos.append(info)
        if not quiet:
            print(
                f"  [+] {out_name:<32} [{num_e}x{out_dim}x{in_dim}] -> L0 MXFP4 + UE8M0 "
                f"scales {len(raw_s)/1e6:.1f}->{len(packed_s_blob)/1e6:.1f} MB ({ratio:.1f}%) "
                f"dict={d3} time={elapsed:.2f}s"
            )
    return infos


def _pack_engram_tables(
    lib: ctypes.CDLL,
    writer: Optional[ctypes.c_void_p],
    engram_dir: Path,
    out_dir: Path,
    max_rows: int = 0,
    chunk_rows: int = 131072,
    quiet: bool = False,
) -> List[Dict[str, Any]]:
    """
    Packs DeepSeek-V4.1-Flash Engram tables (`engram-l1-r0of1.bin`, `engram-l14-r0of1.bin`,
    264 B/row = 256 B FP8 + 8 B UE8M0) via shared 12-bit row-tANS + UE8M0 Top-3 packing.
    - For small/capped tables (<= 524,288 rows) with an active writer, writes directly
      as `.sioq` tensor `layers.{1,14}.engram.embed` (`SIOQ_TIER_ENGRAM_TANS_FP8`).
    - For full production 94 GiB tables, streams chunked sidecars `engram-l{1,14}.sioq-tans`
      with O(1) chunk + superblock random-access index.
    """
    engram_summaries: List[Dict[str, Any]] = []
    # Symlink token-map & manifest if present
    for aux_name in ("engram-token-map.bin", "engram-token-map.bin.json", "engram-manifest.json"):
        src = engram_dir / aux_name
        if src.exists():
            _safe_symlink(src, out_dir / aux_name)

    for layer_id, fname in ((1, "engram-l1-r0of1.bin"), (14, "engram-l14-r0of1.bin")):
        epath = engram_dir / fname
        if not epath.exists():
            continue
        t0 = time.perf_counter()
        fsize = epath.stat().st_size
        total_rows = fsize // 264
        n_rows = min(total_rows, max_rows) if max_rows > 0 else total_rows
        if n_rows <= 0:
            continue

        # Build shared 12-bit tANS probability model from strided sample (up to 8192 rows = 2 MiB)
        sample_n = min(n_rows, 8192)
        stride = max(1, n_rows // sample_n)
        sample_fp8 = bytearray()
        with open(epath, "rb") as f:
            for i in range(sample_n):
                f.seek(i * stride * 264)
                sample_fp8.extend(f.read(256))
        s_arr = (ctypes.c_uint8 * len(sample_fp8)).from_buffer_copy(sample_fp8)
        model = SioqTansModel()
        rc = lib.sioq_tans_build_model(s_arr, len(sample_fp8), ctypes.byref(model))
        if rc != SIOQ_OK:
            raise RuntimeError(f"sioq_tans_build_model failed on {fname}: {rc}")

        # Small/smoke table -> emit directly inside `.sioq` container tensor
        if writer is not None and n_rows <= 524288:
            fp8_all = bytearray(n_rows * 256)
            sc_all = bytearray(n_rows * 8)
            with open(epath, "rb") as f:
                raw_all = f.read(n_rows * 264)
            if np is not None:
                mat = np.frombuffer(raw_all, dtype=np.uint8).reshape(n_rows, 264)
                fp8_bytes = np.ascontiguousarray(mat[:, :256]).tobytes()
                sc_bytes = np.ascontiguousarray(mat[:, 256:]).tobytes()
            else:
                for r in range(n_rows):
                    fp8_all[r * 256 : (r + 1) * 256] = raw_all[r * 264 : r * 264 + 256]
                    sc_all[r * 8 : (r + 1) * 8] = raw_all[r * 264 + 256 : (r + 1) * 264]
                fp8_bytes, sc_bytes = bytes(fp8_all), bytes(sc_all)

            in_fp8 = (ctypes.c_uint8 * len(fp8_bytes)).from_buffer_copy(fp8_bytes)
            table = SioqTansTable()
            rc = lib.sioq_tans_encode_rows(in_fp8, n_rows, 256, ctypes.byref(model), ctypes.byref(table))
            if rc != SIOQ_OK:
                raise RuntimeError(f"sioq_tans_encode_rows failed on {fname}: {rc}")
            try:
                tans_blob = serialize_tans_blob(table)
                tans_tot = int(lib.sioq_tans_total_bytes(ctypes.byref(table)))
            finally:
                lib.sioq_tans_free(ctypes.byref(table))

            packed_sc, _, sc_raw_fb, sc_dict = _pack_ue8m0_bytes(lib, sc_bytes)

            out_name = f"layers.{layer_id}.engram.embed"
            desc = SioqTensorDesc()
            desc.name = out_name.encode("utf-8")[:127]
            desc.tier = SIOQ_TIER_ENGRAM_TANS_FP8
            desc.act_mode = SIOQ_ACT_FP16
            desc.rotation = SIOQ_ROT_NONE
            desc.scale_mode = SIOQ_SCALE_UE8M0_TOP3_PACK
            desc.rows = n_rows
            desc.cols = 256
            desc.num_experts = 1
            desc.split_k_groups = 1

            d_buf = ctypes.create_string_buffer(tans_blob, len(tans_blob))
            s_buf = ctypes.create_string_buffer(packed_sc, len(packed_sc))
            rc = lib.sioq_writer_add_tensor(
                writer,
                ctypes.byref(desc),
                ctypes.cast(d_buf, ctypes.c_void_p),
                len(tans_blob),
                ctypes.cast(s_buf, ctypes.c_void_p),
                len(packed_sc),
                None,
                0,
            )
            if rc != SIOQ_OK:
                raise RuntimeError(f"sioq_writer_add_tensor('{out_name}') failed: {rc}")

            elapsed = time.perf_counter() - t0
            raw_tot = n_rows * 264
            comp_tot = len(tans_blob) + len(packed_sc)
            info = {
                "name": out_name,
                "storage": "sioq_container",
                "rows": n_rows,
                "raw_bytes": raw_tot,
                "compressed_bytes": comp_tot,
                "ratio_pct": round(100.0 * comp_tot / raw_tot, 2),
                "tans_bytes": tans_tot,
                "scale_dict": sc_dict,
                "elapsed_s": round(elapsed, 3),
            }
            engram_summaries.append(info)
            if not quiet:
                print(
                    f"  [+] {out_name:<32} rows={n_rows:,} -> row-tANS+UE8M0 "
                    f"{raw_tot/1e6:.2f}->{comp_tot/1e6:.2f} MB ({info['ratio_pct']:.2f}%) time={elapsed:.2f}s"
                )
        else:
            # Full production streaming chunked sidecar file `engram-l{layer_id}.sioq-tans`
            sidecar_path = out_dir / f"engram-l{layer_id}.sioq-tans"
            num_chunks = (n_rows + chunk_rows - 1) // chunk_rows
            freq_bytes = ctypes.string_at(ctypes.byref(model.freq), 256 * 2)
            # Header: magic(8) + layer_id(4) + total_rows(8) + chunk_rows(4) + num_chunks(4) + freq(512)
            hdr_fixed = struct.pack("<8sIQII", b"SIOQENG1", layer_id, n_rows, chunk_rows, num_chunks)
            chunk_offsets: List[int] = []
            tot_comp = 0
            with open(epath, "rb") as fin, open(sidecar_path, "wb") as fout:
                fout.write(hdr_fixed)
                fout.write(freq_bytes)
                toc_pos = fout.tell()
                fout.write(b"\x00" * (num_chunks * 8))
                for ci in range(num_chunks):
                    c_n = min(chunk_rows, n_rows - ci * chunk_rows)
                    raw_c = fin.read(c_n * 264)
                    if np is not None:
                        mat = np.frombuffer(raw_c, dtype=np.uint8).reshape(c_n, 264)
                        fp8_c = np.ascontiguousarray(mat[:, :256]).tobytes()
                        sc_c = np.ascontiguousarray(mat[:, 256:]).tobytes()
                    else:
                        fp8_c = b"".join(raw_c[r * 264 : r * 264 + 256] for r in range(c_n))
                        sc_c = b"".join(raw_c[r * 264 + 256 : (r + 1) * 264] for r in range(c_n))
                    in_fp8 = (ctypes.c_uint8 * len(fp8_c)).from_buffer_copy(fp8_c)
                    tbl = SioqTansTable()
                    rc = lib.sioq_tans_encode_rows(in_fp8, c_n, 256, ctypes.byref(model), ctypes.byref(tbl))
                    if rc != SIOQ_OK:
                        raise RuntimeError(f"sioq_tans_encode_rows chunk {ci} failed: {rc}")
                    try:
                        sb_blob = ctypes.string_at(tbl.stream, tbl.stream_bytes)
                        ax_blob = serialize_tans_aux(tbl)
                    finally:
                        lib.sioq_tans_free(ctypes.byref(tbl))
                    sc_blob, _, _, _ = _pack_ue8m0_bytes(lib, sc_c)
                    chunk_offsets.append(fout.tell())
                    fout.write(struct.pack("<III", len(sb_blob), len(ax_blob), len(sc_blob)))
                    fout.write(sb_blob)
                    fout.write(ax_blob)
                    fout.write(sc_blob)
                tot_comp = fout.tell()
                fout.seek(toc_pos)
                fout.write(struct.pack(f"<{num_chunks}Q", *chunk_offsets))

            elapsed = time.perf_counter() - t0
            raw_tot = n_rows * 264
            info = {
                "name": f"layers.{layer_id}.engram.embed",
                "storage": sidecar_path.name,
                "rows": n_rows,
                "raw_bytes": raw_tot,
                "compressed_bytes": tot_comp,
                "ratio_pct": round(100.0 * tot_comp / raw_tot, 2),
                "elapsed_s": round(elapsed, 3),
            }
            engram_summaries.append(info)
            if not quiet:
                print(
                    f"  [+] {sidecar_path.name:<32} rows={n_rows:,} -> sidecar row-tANS+UE8M0 "
                    f"{raw_tot/1e9:.2f}->{tot_comp/1e9:.2f} GB ({info['ratio_pct']:.2f}%) time={elapsed:.1f}s"
                )
    return engram_summaries


def convert_dsv41(
    input_dir: Union[str, Path],
    output_dir: Union[str, Path],
    mode: str = "dsv41-l0",  # "dsv41-l0" or "dsv41-p1"
    rate: float = 3.00,
    state_bits: int = 12,
    open_chain: bool = False,
    layers_spec: Optional[str] = None,
    engram_dir: Optional[Union[str, Path]] = None,
    no_engram: bool = False,
    engram_only: bool = False,
    engram_max_rows: int = 0,
    include_mtp: Optional[bool] = None,
    shard_gib: float = 16.0,
    expert_chunk: int = 32,
    verify: bool = True,
    lib_path: Optional[Union[str, Path]] = None,
    gpu_lib_path: Optional[Union[str, Path]] = None,
    metal_dir: Optional[Union[str, Path]] = None,
    use_gpu: Optional[bool] = None,
    calib_hessian: Optional[Union[str, Path]] = None,
    quiet: bool = False,
) -> Dict[str, Any]:
    """
    Production DeepSeek-V4.1-Flash converter (`--mode dsv41-l0` & `--mode dsv41-p1`):
      - `dsv41-l0`: Lossless MXFP4 + `sioq_ue8m0_pack` for all `layers.{L}.ffn.experts.{w1,w3,w2}`
                    and `mtp.{M}.ffn.experts.{w1,w3,w2}`, plus optional Engram row-tANS!
      - `dsv41-p1`: Dequantizes MXFP4 -> GPU 12b Viterbi `3.00 bpw` `.sioq` for routed
                    experts (`layers.{L}.ffn.experts.{w1,w3,w2}`, `num_experts=384`) while
                    keeping `mtp.*` lossless L0!
      - Symlinks untouched non-expert safetensors + tokenizer/config files, writes filtered
        `model.safetensors.index.json`, and updates `config.json` with `"sioq"` block!
    """
    if mode not in ("dsv41-l0", "dsv41-p1"):
        raise ValueError(f"Unsupported DeepSeek-V4.1-Flash mode: {mode}")
    if mode == "dsv41-p1":
        _require_numpy("--mode dsv41-p1")
        if rate not in RATE_BPW_TO_Q4:
            raise ValueError(f"Unsupported rate {rate}")

    in_dir = Path(input_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg_path = in_dir / "config.json"
    idx_path = in_dir / "model.safetensors.index.json"
    cfg_json: Dict[str, Any] = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    idx_json: Dict[str, Any] = json.loads(idx_path.read_text()) if idx_path.exists() else {}
    weight_map: Dict[str, str] = dict(idx_json.get("weight_map", {}))

    layer_exps, mtp_exps = _dsv41_collect_expert_groups(weight_map)
    selected_layers = [] if engram_only else parse_layer_spec(layers_spec, sorted(layer_exps.keys()))
    # Default: include MTP when converting full model (no --layers filter), skip during 1-layer smoke unless --include-mtp
    do_mtp = False if engram_only else (include_mtp if include_mtp is not None else (layers_spec is None))

    lib = load_libsioq(lib_path)
    calib = load_calib_hessian(calib_hessian)
    prof_enum = SIOQ_PROFILE_L0_LOSSLESS if mode == "dsv41-l0" else SIOQ_PROFILE_P1_TRELLIS
    rate_q4 = 16 if mode == "dsv41-l0" else RATE_BPW_TO_Q4[rate]
    max_shard_bytes = max(65536, int(shard_gib * (1024 ** 3)))

    gpu_enc: Optional[SioqGpuEncoder] = None
    if mode == "dsv41-p1" and state_bits == 12 and should_use_gpu(use_gpu, gpu_lib_path):
        cand = SioqGpuEncoder(gpu_lib_path=gpu_lib_path, metal_dir=metal_dir)
        if cand.available:
            gpu_enc = cand

    writer = ctypes.c_void_p()
    rc = lib.sioq_writer_open(
        str(out_dir).encode("utf-8"),
        prof_enum,
        ctypes.c_uint64(max_shard_bytes),
        ctypes.byref(writer),
    )
    if rc != SIOQ_OK:
        if gpu_enc is not None:
            gpu_enc.close()
        raise RuntimeError(f"sioq_writer_open failed: {rc}")

    t_start = time.perf_counter()
    summary_tensors: List[Dict[str, Any]] = []
    engram_infos: List[Dict[str, Any]] = []
    converted_keys: Set[str] = set()
    header_cache: Dict[str, Tuple[int, Dict[str, Any]]] = {}

    def _get_hdr(fn: str) -> Tuple[int, Dict[str, Any]]:
        if fn not in header_cache:
            header_cache[fn] = read_safetensors_header(in_dir / fn)
        return header_cache[fn]

    try:
        if not engram_only:
            for layer_idx in selected_layers:
                eids = layer_exps[layer_idx]
                if mode == "dsv41-l0":
                    infos = _dsv41_pack_l0_expert_bank(
                        lib, writer, in_dir, weight_map, header_cache,
                        f"layers.{layer_idx}", eids, converted_keys, quiet=quiet,
                    )
                    summary_tensors.extend(infos)
                else:
                    # dsv41-p1: Dequantize MXFP4 -> GPU 12b Viterbi P1
                    num_e = len(eids)
                    for proj in ("w1", "w3", "w2"):
                        kw0 = f"layers.{layer_idx}.ffn.experts.{eids[0]}.{proj}.weight"
                        _, hdr0 = _get_hdr(weight_map[kw0])
                        mw0 = hdr0[kw0]
                        out_dim = int(mw0["shape"][0])
                        in_dim = int(mw0["shape"][1]) * 2

                        for e in eids:
                            converted_keys.add(f"layers.{layer_idx}.ffn.experts.{e}.{proj}.weight")
                            converted_keys.add(f"layers.{layer_idx}.ffn.experts.{e}.{proj}.scale")

                        def _dsv_chunk_iter(
                            l_id=layer_idx,
                            pr=proj,
                            ex_ids=eids,
                            od=out_dim,
                            idim=in_dim,
                        ) -> Iterator[Tuple[int, int, Any]]:
                            nplib = _require_numpy("dsv41-p1")
                            step = max(1, expert_chunk)
                            cur_fn: Optional[str] = None
                            cur_fh: Any = None
                            try:
                                for idx0 in range(0, len(ex_ids), step):
                                    idx1 = min(len(ex_ids), idx0 + step)
                                    chunk_buf = nplib.empty((idx1 - idx0, od, idim), dtype=nplib.float32)
                                    for local_i, e in enumerate(ex_ids[idx0:idx1]):
                                        kw = f"layers.{l_id}.ffn.experts.{e}.{pr}.weight"
                                        ks = f"layers.{l_id}.ffn.experts.{e}.{pr}.scale"
                                        fn_w = weight_map[kw]
                                        if fn_w != cur_fn:
                                            if cur_fh is not None:
                                                cur_fh.close()
                                            cur_fn = fn_w
                                            cur_fh = open(in_dir / fn_w, "rb")
                                        bw, hw = _get_hdr(fn_w)
                                        mw = hw[kw]
                                        stw, enw = mw["data_offsets"]
                                        cur_fh.seek(bw + stw)
                                        rw = cur_fh.read(enw - stw)

                                        fn_s = weight_map[ks]
                                        if fn_s != cur_fn:
                                            cur_fh.close()
                                            cur_fn = fn_s
                                            cur_fh = open(in_dir / fn_s, "rb")
                                        bs, hs = _get_hdr(fn_s)
                                        ms = hs[ks]
                                        sts, ens = ms["data_offsets"]
                                        cur_fh.seek(bs + sts)
                                        rs = cur_fh.read(ens - sts)

                                        chunk_buf[local_i] = dequant_dsv41f_mxfp4(
                                            rw, mw["shape"], rs, ms["shape"]
                                        )
                                    yield idx0, idx1, chunk_buf
                            finally:
                                if cur_fh is not None:
                                    cur_fh.close()

                        out_name = f"layers.{layer_idx}.ffn.experts.{proj}"
                        desc, d_arr, d_len, s_arr, s_len, a_arr, a_len, t_info = _encode_stacked_p1_bank(
                            lib,
                            gpu_enc,
                            _dsv_chunk_iter(),
                            num_e,
                            out_dim,
                            in_dim,
                            out_name,
                            rate_q4,
                            state_bits,
                            open_chain,
                            calib=calib,
                            alt_hessian_keys=(f"L{layer_idx}.{proj}",),
                        )
                        rc = lib.sioq_writer_add_tensor(
                            writer,
                            ctypes.byref(desc),
                            d_arr.ctypes.data_as(ctypes.c_void_p),
                            d_len,
                            s_arr.ctypes.data_as(ctypes.c_void_p),
                            s_len,
                            a_arr.ctypes.data_as(ctypes.c_void_p) if a_arr is not None else None,
                            a_len,
                        )
                        if rc != SIOQ_OK:
                            raise RuntimeError(f"sioq_writer_add_tensor('{out_name}') failed: {rc}")
                        summary_tensors.append(t_info)
                        if not quiet:
                            print(
                                f"  [+] {out_name:<32} [{num_e}x{out_dim}x{in_dim}] -> "
                                f"{t_info['tier']} ({t_info['backend']}) snr={t_info['snr_db']:.2f} dB "
                                f"time={t_info['elapsed_s']:.2f}s ({t_info['msteps_per_s']:.1f} Msteps/s)"
                            )

            # MTP experts are ALWAYS lossless L0 (in both dsv41-l0 and dsv41-p1!)
            if do_mtp:
                for mtp_idx, eids in mtp_exps.items():
                    infos = _dsv41_pack_l0_expert_bank(
                        lib, writer, in_dir, weight_map, header_cache,
                        f"mtp.{mtp_idx}", eids, converted_keys, quiet=quiet,
                    )
                    summary_tensors.extend(infos)

        # Engram packing (dsv41-l0 or whenever --engram-dir is passed and not --no-engram)
        if engram_dir and not no_engram:
            engram_infos = _pack_engram_tables(
                lib,
                writer,
                Path(engram_dir),
                out_dir,
                max_rows=engram_max_rows,
                quiet=quiet,
            )

        rc = lib.sioq_writer_finalize(writer)
        if rc != SIOQ_OK:
            raise RuntimeError(f"sioq_writer_finalize failed: {rc}")
    finally:
        lib.sioq_writer_close(writer)
        if gpu_enc is not None:
            gpu_enc.close()

    # Symlink untouched safetensors (holding non-expert weights) + tokenizer/aux files
    for item in sorted(in_dir.iterdir()):
        if item.name in ("config.json", "model.safetensors.index.json") or item.name.startswith("."):
            continue
        _safe_symlink(item, out_dir / item.name)

    # Write filtered model.safetensors.index.json removing converted expert keys
    if idx_json:
        filtered_wm = {k: v for k, v in weight_map.items() if k not in converted_keys}
        new_idx = dict(idx_json)
        new_idx["weight_map"] = filtered_wm
        (out_dir / "model.safetensors.index.json").write_text(json.dumps(new_idx, indent=2) + "\n")

    # Update config.json with clean `"sioq"` metadata block
    if cfg_json:
        new_cfg = dict(cfg_json)
        new_cfg["sioq"] = {
            "mode": "sioq",
            "version": 5,
            "profile": "L0" if mode == "dsv41-l0" else "P1",
            "model_mode": mode,
            "rate_q4": rate_q4,
            "rate_bpw": 4.0 if mode == "dsv41-l0" else rate,
            "state_bits": 0 if mode == "dsv41-l0" else state_bits,
            "open_chain": False if mode == "dsv41-l0" else open_chain,
            "rotation": "none" if mode == "dsv41-l0" else "fwht128_2d_signs",
            "codebook": "none" if mode == "dsv41-l0" else "pop25",
            "shard_gib": shard_gib,
            "num_experts": len(next(iter(layer_exps.values()))) if layer_exps else 384,
            "converted_layers": selected_layers,
            "mtp_lossless_l0": do_mtp,
            "engram": engram_infos,
            "tensor_pattern": "layers.{L}.ffn.experts.{w1,w3,w2}",
        }
        (out_dir / "config.json").write_text(json.dumps(new_cfg, indent=2) + "\n")

    total_elapsed = time.perf_counter() - t_start
    result: Dict[str, Any] = {
        "mode": mode,
        "output_dir": str(out_dir),
        "layers": selected_layers,
        "mtp_included": do_mtp,
        "rate": 4.0 if mode == "dsv41-l0" else rate,
        "open_chain": open_chain if mode == "dsv41-p1" else False,
        "gpu_used": gpu_enc is not None,
        "elapsed_s": round(total_elapsed, 3),
        "tensors": summary_tensors,
        "engram": engram_infos,
        "verified": False,
        "shard_count": 0,
    }
    if verify:
        v_info = verify_sioq_container(out_dir, lib_path=lib_path)
        result["verified"] = True
        result["shard_count"] = v_info["shard_count"]
        result["verified_tensor_count"] = v_info["tensor_count"]
        if not quiet:
            print(
                f"  [OK] DeepSeek-V4.1-Flash ({mode}) verified: {v_info['tensor_count']} tensors "
                f"in {v_info['shard_count']} shard(s), total={total_elapsed:.2f}s (CRC32C PASS)"
            )
    return result


def _unpack_ue8m0_blob(lib: ctypes.CDLL, blob: bytes, num_scales: int) -> bytes:
    """Decodes a SIOQ UE8M0 scale blob (raw or 4-byte-header Top-3 popcount) back to raw uint8[num_scales]."""
    if len(blob) == num_scales:
        return blob
    if len(blob) < 4:
        raise ValueError(f"Truncated UE8M0 scale blob: {len(blob)} bytes for {num_scales} scales")
    d0, d1, d2, is_raw = blob[0], blob[1], blob[2], blob[3]
    if is_raw & 1:
        if len(blob) < 4 + num_scales:
            raise ValueError(f"Truncated raw UE8M0 blob: {len(blob)} < {4 + num_scales}")
        return blob[4 : 4 + num_scales]
    n_words = (num_scales + 15) // 16
    n_sbs = (num_scales + 127) // 128
    w_bytes = n_words * 4
    s_bytes = n_sbs * 4
    exc_off = 4 + w_bytes + s_bytes
    if len(blob) < exc_off:
        raise ValueError(f"Truncated packed UE8M0 blob: {len(blob)} < {exc_off}")
    w_buf = ctypes.create_string_buffer(blob[4 : 4 + w_bytes], w_bytes)
    s_buf = ctypes.create_string_buffer(blob[4 + w_bytes : exc_off], s_bytes)
    exc_bytes = blob[exc_off:]
    e_buf = ctypes.create_string_buffer(exc_bytes, max(1, len(exc_bytes)))
    packed = SioqUe8m0Packed()
    packed.dict[0], packed.dict[1], packed.dict[2] = d0, d1, d2
    packed.is_raw = 0
    packed.num_scales = num_scales
    packed.num_words = n_words
    packed.num_superblocks = n_sbs
    packed.num_exceptions = len(exc_bytes)
    packed.words = ctypes.cast(w_buf, ctypes.POINTER(ctypes.c_uint32))
    packed.sb_exc_offsets = ctypes.cast(s_buf, ctypes.POINTER(ctypes.c_uint32))
    packed.exceptions = ctypes.cast(e_buf, ctypes.POINTER(ctypes.c_uint8))
    out_arr = (ctypes.c_uint8 * num_scales)()
    rc = lib.sioq_ue8m0_decode_all(ctypes.byref(packed), out_arr)
    if rc != SIOQ_OK:
        raise RuntimeError(f"sioq_ue8m0_decode_all failed: {rc}")
    return bytes(out_arr)


def _load_router_histogram_counts(
    hist_path: Optional[Union[str, Path]],
    num_layers: int = 40,
    num_experts: int = 384,
) -> Tuple[List[List[int]], str]:
    """Loads [L][E] router counts from a .bin (uint32 LE) or .json file, or falls back to repo default / uniform."""
    candidates: List[Path] = []
    if hist_path is not None:
        candidates.append(Path(hist_path))
    else:
        repo_root = Path(__file__).resolve().parent.parent
        candidates.append(repo_root / "results" / "dsv41-v6" / "r37_route_hist_balanced.bin")

    for p in candidates:
        if not p.exists():
            continue
        if p.suffix == ".bin":
            raw = p.read_bytes()
            expected = num_layers * num_experts * 4
            if len(raw) != expected:
                raise ValueError(f"Router histogram {p} is {len(raw)} B, expected {expected} B ({num_layers}x{num_experts} u32)")
            vals = struct.unpack(f"<{num_layers * num_experts}I", raw)
            counts = [list(vals[l * num_experts : (l + 1) * num_experts]) for l in range(num_layers)]
            return counts, str(p)
        data = json.loads(p.read_text())
        if isinstance(data, list) and len(data) == num_layers:
            return [[int(x) for x in row] for row in data], str(p)
        for key in ("counts_by_layer", "counts", "histogram"):
            if isinstance(data, dict) and key in data and isinstance(data[key], list):
                return [[int(x) for x in row] for row in data[key]], str(p)

    counts = [[max(1, int(10000 / ((e + 1) ** 0.7))) for e in range(num_experts)] for _ in range(num_layers)]
    return counts, "synthetic_zipf_fallback"


def _dsv41_v6_mixed_seeds(layer_idx: int, proj: str) -> Tuple[int, int]:
    """Deterministic per-layer FWHT-128 seeds where w1 & w3 share rot_seed_right for dual single-launch dispatch."""
    def _h64(tag: str) -> int:
        return struct.unpack("<Q", hashlib.sha256(tag.encode("utf-8")).digest()[:8])[0] or 1

    seed_l = _h64(f"sioq_v61_dsv41:L{layer_idx}:{proj}:left")
    if proj in ("w1", "w3"):
        seed_r = _h64(f"sioq_v61_dsv41:L{layer_idx}:w1w3:right")
    else:
        seed_r = _h64(f"sioq_v61_dsv41:L{layer_idx}:w2:right")
    return seed_l, seed_r


def pack_l0_hot_clustered_bank(
    codes_e: np.ndarray,
    scales_e: np.ndarray,
    hot_scores: np.ndarray,
    hot_frac: float = 0.25,
) -> Tuple[bytes, bytes, bytes, int]:
    """N5 Lossless L0 Hot-Expert Contiguous Clustering (0-ULP).

    Reorders a native MXFP4 expert bank [E, ...] so the top `hot_frac` experts by
    router frequency occupy a strictly contiguous 128B-aligned physical prefix ahead
    of the remaining lossless MXFP4 experts, indexed by a 32B-per-expert
    `sioq_expert_tier_entry_t[E]` table (`aux`) preserving logical expert IDs.
    """
    e_cnt = int(codes_e.shape[0])
    if e_cnt <= 0 or int(scales_e.shape[0]) != e_cnt or len(hot_scores) != e_cnt:
        raise ValueError("codes_e, scales_e, and hot_scores must agree on E")
    hot_n = max(1, min(e_cnt, int(round(e_cnt * float(hot_frac)))))
    order = np.argsort(-np.asarray(hot_scores, dtype=np.float64), kind="stable")
    hot_set = set(int(x) for x in order[:hot_n])
    phys_order = [int(x) for x in order[:hot_n]] + [i for i in range(e_cnt) if i not in hot_set]

    c_chunks: List[bytes] = []
    s_chunks: List[bytes] = []
    entries: List[Optional[bytes]] = [None] * e_cnt
    c_off = 0
    s_off = 0
    FLAG_ROW_MAJOR_FP4 = 1 << 6
    for slot, eid in enumerate(phys_order):
        cb = np.ascontiguousarray(codes_e[eid]).tobytes()
        sb = np.ascontiguousarray(scales_e[eid]).tobytes()
        pad_c = (-len(cb)) & 127
        pad_s = (-len(sb)) & 15
        c_chunks.append(cb)
        if pad_c:
            c_chunks.append(b"\x00" * pad_c)
        s_chunks.append(sb)
        if pad_s:
            s_chunks.append(b"\x00" * pad_s)
        flags = FLAG_ROW_MAJOR_FP4 | (SIOQ_EXPERT_FLAG_HOT_CONTIG if slot < hot_n else 0)
        # struct sioq_expert_tier_entry_t: <IHHHH I Q II (32 bytes)
        entries[eid] = struct.pack(
            "<IHHHHIQII",
            eid,
            SIOQ_TIER_MXFP4,
            16,
            0,
            flags,
            len(cb),
            c_off,
            s_off,
            len(sb),
        )
        c_off += len(cb) + pad_c
        s_off += len(sb) + pad_s
    return b"".join(c_chunks), b"".join(s_chunks), b"".join(entries), hot_n


def convert_dsv41_v6_mixed(
    input_dir: Union[str, Path],
    output_dir: Union[str, Path],
    router_histogram: Optional[Union[str, Path]] = None,
    alloc_mode: str = "var_hot_v61",
    state_bits: int = 12,
    open_chain: bool = False,
    layers_spec: Optional[str] = None,
    shard_gib: float = 16.0,
    verify: bool = True,
    lib_path: Optional[Union[str, Path]] = None,
    gpu_lib_path: Optional[Union[str, Path]] = None,
    metal_dir: Optional[Union[str, Path]] = None,
    use_gpu: Optional[bool] = None,
    calib_hessian: Optional[Union[str, Path]] = None,
    quiet: bool = False,
) -> Dict[str, Any]:
    """
    Production SIOQ v0.6.1 Mixed-Tier DeepSeek-V4.1-Flash Converter (`--mode dsv41-v6-mixed`):
      - Reads real MXFP4 experts from EITHER raw safetensors OR an existing lossless `.sioq` L0/L0-v6 pack!
      - Uses `sioq_planner.allocate_histogram_expert_tiers(..., mode="var_hot_v61")` for cross-layer
        histogram + OOD-prior allocation (15% MXFP4 hot + 25% 3.00b warm + 60% 2.50b cold).
      - Packs each `layers.{L}.ffn.experts.{w1,w3,w2}` as a real `SIOQ_TIER_MIXED_EXPERT_BANK`
        (`version_major=6`, `SIOQ_HDR_FLAG_PER_EXPERT_TIER | SIOQ_HDR_FLAG_HOT_COLD_SPLIT`) with:
          * Hot MXFP4 experts stored FIRST (contiguous hot-cold split, lossless raw row-major FP4 + Top-3 UE8M0)
          * Warm (3.00b, rate_q4=12) & Cold (2.50b, rate_q4=10) encoded via GPU/CPU ring128 trellis
          * 32 B/expert `SioqExpertTierEntry[384]` aux table indexed by logical `expert_id`
          * Shared `rot_seed_right` across `w1` & `w3` so `TensorFold-sioq` runs single-launch dual `w1+w3`!
    """
    if open_chain:
        raise ValueError(
            "dsv41-v6-mixed does not support --open-chain because MIXED_EXPERT_BANK uses aux "
            "for the per-expert SioqExpertTierEntry table (no per-expert seed offset)."
        )
    nplib = _require_numpy("--mode dsv41-v6-mixed")
    in_dir = Path(input_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tools_dir = str(Path(__file__).resolve().parent)
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import sioq_planner  # type: ignore[import-not-found]

    lib = load_libsioq(lib_path)
    calib = load_calib_hessian(calib_hessian)

    has_sioq_in = (in_dir / "model-00000.sioq").exists() or any(in_dir.glob("*.sioq"))
    cfg_path = in_dir / "config.json"
    idx_path = in_dir / "model.safetensors.index.json"
    cfg_json: Dict[str, Any] = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    idx_json: Dict[str, Any] = json.loads(idx_path.read_text()) if idx_path.exists() else {}
    weight_map: Dict[str, str] = dict(idx_json.get("weight_map", {}))

    in_reader = ctypes.c_void_p()
    layer_exps: Dict[int, List[int]] = {}
    avail_layers: List[int] = []
    num_experts = 384

    if has_sioq_in:
        rc = lib.sioq_reader_open(str(in_dir).encode("utf-8"), ctypes.byref(in_reader))
        if rc != SIOQ_OK:
            raise RuntimeError(f"sioq_reader_open('{in_dir}') failed: {rc}")
        t_cnt = int(lib.sioq_reader_tensor_count(in_reader))
        layer_set: Set[int] = set()
        for ti in range(t_cnt):
            dp = lib.sioq_reader_tensor_at(in_reader, ti)
            if not dp:
                continue
            tname = dp.contents.name.decode("utf-8", errors="replace")
            m = re.match(r"^(?:model\.)?layers\.(\d+)\.ffn\.experts\.w1$", tname)
            if m:
                layer_set.add(int(m.group(1)))
                if dp.contents.num_experts > 0:
                    num_experts = int(dp.contents.num_experts)
        avail_layers = sorted(layer_set)
    else:
        layer_exps, _ = _dsv41_collect_expert_groups(weight_map)
        avail_layers = sorted(layer_exps.keys())
        if avail_layers:
            num_experts = len(layer_exps[avail_layers[0]])

    if not avail_layers:
        if in_reader:
            lib.sioq_reader_close(in_reader)
        raise RuntimeError(f"No DeepSeek-V4.1-Flash expert layers found in {in_dir}")

    selected_layers = parse_layer_spec(layers_spec, avail_layers)
    total_model_layers = max(40, max(avail_layers) + 1)
    counts_by_layer, hist_src = _load_router_histogram_counts(
        router_histogram, num_layers=total_model_layers, num_experts=num_experts
    )
    alloc = sioq_planner.allocate_histogram_expert_tiers(counts_by_layer, mode=alloc_mode)
    layer_tiers_all = alloc["layer_tiers"]

    gpu_enc: Optional[SioqGpuEncoder] = None
    if state_bits == 12 and should_use_gpu(use_gpu, gpu_lib_path):
        cand = SioqGpuEncoder(gpu_lib_path=gpu_lib_path, metal_dir=metal_dir)
        if cand.available:
            gpu_enc = cand

    max_shard_bytes = max(65536, int(shard_gib * (1024 ** 3)))
    writer = ctypes.c_void_p()
    rc = lib.sioq_writer_open(
        str(out_dir).encode("utf-8"),
        SIOQ_PROFILE_P1_MIXED_V6,
        ctypes.c_uint64(max_shard_bytes),
        ctypes.byref(writer),
    )
    if rc != SIOQ_OK:
        if gpu_enc is not None:
            gpu_enc.close()
        if in_reader:
            lib.sioq_reader_close(in_reader)
        raise RuntimeError(f"sioq_writer_open failed: {rc}")

    lib.sioq_writer_set_version(writer, 6)
    hdr_flags = SIOQ_HDR_FLAG_PER_EXPERT_TIER | SIOQ_HDR_FLAG_HOT_COLD_SPLIT | SIOQ_HDR_FLAG_WEIGHTS_SHA256
    lib.sioq_writer_set_flags(writer, hdr_flags)

    t_start = time.perf_counter()
    summary_tensors: List[Dict[str, Any]] = []
    converted_keys: Set[str] = set()
    written_names: Set[str] = set()
    weight_meta: List[Tuple[bytes, int, int, int, int, int, int, int, int, int, int]] = []
    has_i8_head = False
    has_fp4_head = False
    header_cache: Dict[str, Tuple[int, Dict[str, Any]]] = {}

    def _get_hdr(fn: str) -> Tuple[int, Dict[str, Any]]:
        if fn not in header_cache:
            header_cache[fn] = read_safetensors_header(in_dir / fn)
        return header_cache[fn]

    def _align_ba(ba: bytearray, align: int) -> int:
        rem = len(ba) % align
        if rem:
            ba.extend(b"\x00" * (align - rem))
        return len(ba)

    gb_r300 = int(lib.sioq_ring128_group_bytes(12))
    gb_r250 = int(lib.sioq_ring128_group_bytes(10))
    FLAG_ROW_MAJOR_FP4 = 1 << 6

    try:
        for layer_idx in selected_layers:
            ltiers = layer_tiers_all[layer_idx]
            tier_rank = {"MXFP4": 0, "3.00b": 1, "2.50b": 2}
            phys_order = sorted(range(num_experts), key=lambda e: (tier_rank.get(ltiers[e][0], 2), e))

            for proj in ("w1", "w3", "w2"):
                t0 = time.perf_counter()
                out_name = f"layers.{layer_idx}.ffn.experts.{proj}"

                exp_w_bytes: List[bytes] = []
                exp_s_bytes: List[bytes] = []
                out_dim = 0
                in_dim = 0

                if has_sioq_in:
                    dp = lib.sioq_reader_find_tensor(in_reader, out_name.encode("utf-8"))
                    if not dp:
                        dp = lib.sioq_reader_find_tensor(in_reader, f"model.{out_name}".encode("utf-8"))
                    if not dp:
                        raise RuntimeError(f"Tensor '{out_name}' not found in {in_dir}")
                    d_in = dp.contents
                    n_e = int(d_in.num_experts)
                    in_dim = int(d_in.cols)
                    out_dim = int(d_in.rows // n_e) if (d_in.rows > 0 and d_in.rows == (d_in.data_bytes * 2) // in_dim) else int(d_in.rows)
                    dp_ptr = ctypes.c_void_p()
                    sp_ptr = ctypes.c_void_p()
                    ap_ptr = ctypes.c_void_p()
                    rc = lib.sioq_reader_tensor_views(
                        in_reader, dp, ctypes.byref(dp_ptr), ctypes.byref(sp_ptr), ctypes.byref(ap_ptr)
                    )
                    if rc != SIOQ_OK:
                        raise RuntimeError(f"sioq_reader_tensor_views('{out_name}') failed: {rc}")
                    all_s_blob = ctypes.string_at(sp_ptr.value, int(d_in.scale_bytes))
                    num_scales_all = n_e * out_dim * (in_dim // 32)
                    all_s_raw = _unpack_ue8m0_blob(lib, all_s_blob, num_scales_all)
                    e_wb = out_dim * (in_dim // 2)
                    e_sb = out_dim * (in_dim // 32)
                    for e in range(n_e):
                        exp_w_bytes.append(ctypes.string_at(dp_ptr.value + e * e_wb, e_wb))
                        exp_s_bytes.append(all_s_raw[e * e_sb : (e + 1) * e_sb])
                    del all_s_blob, all_s_raw
                else:
                    eids = layer_exps[layer_idx]
                    cur_fn: Optional[str] = None
                    cur_fh: Any = None
                    try:
                        for e in eids:
                            kw = f"layers.{layer_idx}.ffn.experts.{e}.{proj}.weight"
                            ks = f"layers.{layer_idx}.ffn.experts.{e}.{proj}.scale"
                            converted_keys.add(kw)
                            converted_keys.add(ks)
                            fn_w = weight_map[kw]
                            if fn_w != cur_fn:
                                if cur_fh is not None:
                                    cur_fh.close()
                                cur_fn = fn_w
                                cur_fh = open(in_dir / fn_w, "rb")
                            bw, hw = _get_hdr(fn_w)
                            mw = hw[kw]
                            out_dim = int(mw["shape"][0])
                            in_dim = int(mw["shape"][1]) * 2
                            stw, enw = mw["data_offsets"]
                            cur_fh.seek(bw + stw)
                            exp_w_bytes.append(cur_fh.read(enw - stw))

                            fn_s = weight_map[ks]
                            if fn_s != cur_fn:
                                cur_fh.close()
                                cur_fn = fn_s
                                cur_fh = open(in_dir / fn_s, "rb")
                            bs, hs = _get_hdr(fn_s)
                            ms = hs[ks]
                            sts, ens = ms["data_offsets"]
                            cur_fh.seek(bs + sts)
                            exp_s_bytes.append(cur_fh.read(ens - sts))
                    finally:
                        if cur_fh is not None:
                            cur_fh.close()

                seed_l, seed_r = _dsv41_v6_mixed_seeds(layer_idx, proj)
                tc_count = in_dim // 128
                tile_rows = (out_dim + 127) // 128
                trel_scale_cnt = tile_rows * tc_count

                data_bank = bytearray()
                scale_bank = bytearray()
                entries = (SioqExpertTierEntry * num_experts)()

                tier_stats: Dict[str, Dict[str, float]] = {
                    "MXFP4": {"count": 0, "data_bytes": 0, "scale_bytes": 0, "sig": 0.0, "err": 0.0},
                    "3.00b": {"count": 0, "data_bytes": 0, "scale_bytes": 0, "sig": 0.0, "err": 0.0},
                    "2.50b": {"count": 0, "data_bytes": 0, "scale_bytes": 0, "sig": 0.0, "err": 0.0},
                }
                h_arr = lookup_hessian_for_tensor(
                    calib,
                    out_name,
                    alt_keys=(f"model.{out_name}", f"layers.{layer_idx}.ffn.{proj}"),
                )
                h_full_f64 = (
                    nplib.ascontiguousarray(h_arr, dtype=nplib.float64)
                    if (h_arr is not None and h_arr.ndim == 2 and h_arr.shape == (in_dim, in_dim))
                    else None
                )
                if h_full_f64 is not None:
                    backend = f"cpu_hessian_ldl_{state_bits}b"
                elif gpu_enc is not None and state_bits == 12:
                    backend = "gpu_viterbi_12b"
                else:
                    backend = f"cpu_viterbi_{state_bits}b"

                for e in phys_order:
                    t_name = ltiers[e][0]
                    d_off = _align_ba(data_bank, 128)
                    s_off = _align_ba(scale_bank, 16)

                    if t_name == "MXFP4":
                        rw = exp_w_bytes[e]
                        rs = exp_s_bytes[e]
                        packed_s_blob, _, _, _ = _pack_ue8m0_bytes(lib, rs)
                        data_bank.extend(rw)
                        scale_bank.extend(packed_s_blob)
                        entries[e] = SioqExpertTierEntry(
                            expert_id=e,
                            sub_tier=SIOQ_TIER_MXFP4,
                            rate_q4=16,
                            codebook=0,
                            flags=FLAG_ROW_MAJOR_FP4,
                            data_bytes=len(rw),
                            data_rel_off=d_off,
                            scale_rel_off=s_off,
                            scale_bytes=len(packed_s_blob),
                        )
                        tier_stats["MXFP4"]["count"] += 1
                        tier_stats["MXFP4"]["data_bytes"] += len(rw)
                        tier_stats["MXFP4"]["scale_bytes"] += len(packed_s_blob)
                    else:
                        rate_q4 = 12 if t_name == "3.00b" else 10
                        gbytes = gb_r300 if rate_q4 == 12 else gb_r250
                        e_db = (out_dim // 32) * tc_count * gbytes
                        e_st = nplib.empty(e_db, dtype=nplib.uint8)
                        e_sc = nplib.empty(trel_scale_cnt, dtype=nplib.uint16)

                        ew = dequant_dsv41f_mxfp4(
                            exp_w_bytes[e],
                            (out_dim, in_dim // 2),
                            exp_s_bytes[e],
                            (out_dim, in_dim // 32),
                        )
                        if h_full_f64 is not None:
                            cfg = SioqTrellisCfg(
                                rate_q4=rate_q4,
                                state_bits=state_bits,
                                codebook=SIOQ_CB_POP25,
                                open_chain=False,
                                max_closures=3,
                                scale_override=0.0,
                            )
                            hcfg = SioqHessianCfg(damp_ratio=0.01, use_block_ldl=True)
                            hstats = SioqHessianStats()
                            rc = lib.sioq_hessian_quantize_matrix(
                                ew.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                h_full_f64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                                out_dim,
                                in_dim,
                                ctypes.byref(cfg),
                                ctypes.byref(hcfg),
                                seed_l,
                                seed_r,
                                e_st.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                                e_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                                None,
                                ctypes.byref(hstats),
                            )
                            if rc != SIOQ_OK:
                                raise RuntimeError(f"sioq_hessian_quantize_matrix failed on {out_name}[{e}]: {rc}")
                            sig_e = float(nplib.sum(ew.astype(nplib.float64) ** 2))
                            err_e = (
                                sig_e / (10.0 ** (hstats.unweighted_snr_db / 10.0))
                                if hstats.unweighted_snr_db > 0
                                else 0.0
                            )
                        elif gpu_enc is not None and state_bits == 12:
                            sig_e, err_e = gpu_enc.encode_matrix_p1_slice(
                                ew.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                out_dim,
                                in_dim,
                                out_dim,
                                0,
                                rate_q4,
                                False,
                                SIOQ_CB_POP25,
                                seed_l,
                                seed_r,
                                e_st.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                                e_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                                None,
                                compute_snr=True,
                            )
                        else:
                            cfg = SioqTrellisCfg(
                                rate_q4=rate_q4,
                                state_bits=state_bits,
                                codebook=SIOQ_CB_POP25,
                                open_chain=False,
                                max_closures=3,
                                scale_override=0.0,
                            )
                            stats = SioqTrellisStats()
                            rc = lib.sioq_trellis_encode_matrix(
                                ew.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                out_dim,
                                in_dim,
                                ctypes.byref(cfg),
                                seed_l,
                                seed_r,
                                e_st.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                                e_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                                None,
                                ctypes.byref(stats),
                            )
                            if rc != SIOQ_OK:
                                raise RuntimeError(f"sioq_trellis_encode_matrix failed on {out_name}[{e}]: {rc}")
                            sig_e = float(nplib.sum(ew.astype(nplib.float64) ** 2))
                            err_e = stats.mse * float(out_dim * in_dim)

                        d_bytes_e = e_st.tobytes()
                        s_bytes_e = e_sc.tobytes()
                        data_bank.extend(d_bytes_e)
                        scale_bank.extend(s_bytes_e)
                        entries[e] = SioqExpertTierEntry(
                            expert_id=e,
                            sub_tier=SIOQ_TIER_TRELLIS_I8,
                            rate_q4=rate_q4,
                            codebook=SIOQ_CB_POP25,
                            flags=(1 << 4) if state_bits == 12 else 0,
                            data_bytes=len(d_bytes_e),
                            data_rel_off=d_off,
                            scale_rel_off=s_off,
                            scale_bytes=len(s_bytes_e),
                        )
                        tk = "3.00b" if rate_q4 == 12 else "2.50b"
                        tier_stats[tk]["count"] += 1
                        tier_stats[tk]["data_bytes"] += len(d_bytes_e)
                        tier_stats[tk]["scale_bytes"] += len(s_bytes_e)
                        tier_stats[tk]["sig"] += sig_e
                        tier_stats[tk]["err"] += err_e

                _align_ba(data_bank, 128)
                _align_ba(scale_bank, 16)
                aux_bytes = bytes(entries)

                desc = SioqTensorDesc()
                desc.name = out_name.encode("utf-8")[:127]
                desc.tier = SIOQ_TIER_MIXED_EXPERT_BANK
                desc.act_mode = SIOQ_ACT_FP16
                desc.rotation = SIOQ_ROT_H128
                desc.scale_mode = SIOQ_SCALE_NONE
                desc.codebook = SIOQ_CB_POP25
                desc.rate_q4 = 11
                desc.state_bits = state_bits
                desc.rows = out_dim
                desc.cols = in_dim
                desc.num_experts = num_experts
                desc.split_k_groups = 4
                desc.rot_seed_left = seed_l
                desc.rot_seed_right = seed_r

                d_arr = (ctypes.c_uint8 * len(data_bank)).from_buffer(data_bank)
                s_arr = (ctypes.c_uint8 * len(scale_bank)).from_buffer(scale_bank)
                a_arr = ctypes.create_string_buffer(aux_bytes, len(aux_bytes))
                rc = lib.sioq_writer_add_tensor(
                    writer,
                    ctypes.byref(desc),
                    ctypes.cast(d_arr, ctypes.c_void_p),
                    len(data_bank),
                    ctypes.cast(s_arr, ctypes.c_void_p),
                    len(scale_bank),
                    ctypes.cast(a_arr, ctypes.c_void_p),
                    len(aux_bytes),
                )
                if rc != SIOQ_OK:
                    raise RuntimeError(f"sioq_writer_add_tensor('{out_name}') failed: {rc}")
                crc = lib.sioq_crc32c(ctypes.cast(d_arr, ctypes.c_void_p), len(data_bank), 0)
                if len(scale_bank) > 0:
                    crc = lib.sioq_crc32c(ctypes.cast(s_arr, ctypes.c_void_p), len(scale_bank), crc)
                if len(aux_bytes) > 0:
                    crc = lib.sioq_crc32c(ctypes.cast(a_arr, ctypes.c_void_p), len(aux_bytes), crc)
                written_names.add(out_name)
                written_names.add(f"model.{out_name}")
                weight_meta.append((
                    out_name.encode("utf-8")[:127],
                    int(desc.tier),
                    int(desc.rows),
                    int(desc.cols),
                    int(desc.num_experts),
                    int(desc.rate_q4),
                    int(desc.codebook),
                    int(crc),
                    len(data_bank),
                    len(scale_bank),
                    len(aux_bytes),
                ))

                elapsed = time.perf_counter() - t0
                tot_weights = num_experts * out_dim * in_dim
                tot_bytes = len(data_bank) + len(scale_bank) + len(aux_bytes)
                eff_bpw = (tot_bytes * 8.0) / tot_weights
                snr_30 = (
                    10.0 * math.log10(tier_stats["3.00b"]["sig"] / max(tier_stats["3.00b"]["err"], 1e-30))
                    if tier_stats["3.00b"]["sig"] > 0
                    else 0.0
                )
                snr_25 = (
                    10.0 * math.log10(tier_stats["2.50b"]["sig"] / max(tier_stats["2.50b"]["err"], 1e-30))
                    if tier_stats["2.50b"]["sig"] > 0
                    else 0.0
                )
                t_info = {
                    "name": out_name,
                    "num_experts": num_experts,
                    "shape": [num_experts, out_dim, in_dim],
                    "tier": "MIXED_EXPERT_BANK",
                    "alloc_mode": alloc_mode,
                    "backend": backend,
                    "state_bits": state_bits,
                    "counts": {k: int(v["count"]) for k, v in tier_stats.items()},
                    "data_bytes": len(data_bank),
                    "scale_bytes": len(scale_bank),
                    "aux_bytes": len(aux_bytes),
                    "total_bytes": tot_bytes,
                    "effective_bpw": round(eff_bpw, 4),
                    "snr_300b_db": round(snr_30, 3),
                    "snr_250b_db": round(snr_25, 3),
                    "elapsed_s": round(elapsed, 3),
                }
                summary_tensors.append(t_info)
                if not quiet:
                    print(
                        f"  [+] {out_name:<32} [{num_experts}x{out_dim}x{in_dim}] -> MIXED_BANK ({backend}) "
                        f"hot={int(tier_stats['MXFP4']['count'])} warm3.0={int(tier_stats['3.00b']['count'])}({snr_30:.2f}dB) "
                        f"cold2.5={int(tier_stats['2.50b']['count'])}({snr_25:.2f}dB) "
                        f"size={tot_bytes/1e9:.3f}GB ({eff_bpw:.4f} bpw) time={elapsed:.2f}s"
                    )

        # Passthrough companion tensors from input SIOQ pack (lossless MTP experts, lm_head.i8h, lm_head.fp4h)
        passthrough_names: List[str] = []
        if has_sioq_in and in_reader:
            t_cnt_in = int(lib.sioq_reader_tensor_count(in_reader))
            for ti in range(t_cnt_in):
                dp_in = lib.sioq_reader_tensor_at(in_reader, ti)
                if not dp_in:
                    continue
                d_copy = SioqTensorDesc()
                ctypes.memmove(ctypes.byref(d_copy), dp_in, ctypes.sizeof(SioqTensorDesc))
                tname = d_copy.name.decode("utf-8", errors="replace")
                if tname in written_names:
                    continue
                if re.match(r"^(?:model\.)?layers\.(\d+)\.ffn\.experts\.", tname):
                    continue
                dp_ptr = ctypes.c_void_p()
                sp_ptr = ctypes.c_void_p()
                ap_ptr = ctypes.c_void_p()
                rc = lib.sioq_reader_tensor_views(
                    in_reader, dp_in, ctypes.byref(dp_ptr), ctypes.byref(sp_ptr), ctypes.byref(ap_ptr)
                )
                if rc != SIOQ_OK:
                    raise RuntimeError(f"sioq_reader_tensor_views('{tname}') failed: {rc}")
                rc = lib.sioq_writer_add_tensor(
                    writer,
                    ctypes.byref(d_copy),
                    dp_ptr if d_copy.data_bytes > 0 else None,
                    int(d_copy.data_bytes),
                    sp_ptr if d_copy.scale_bytes > 0 else None,
                    int(d_copy.scale_bytes),
                    ap_ptr if d_copy.aux_bytes > 0 else None,
                    int(d_copy.aux_bytes),
                )
                if rc != SIOQ_OK:
                    raise RuntimeError(f"sioq_writer_add_tensor passthrough '{tname}' failed: {rc}")
                passthrough_names.append(tname)
                if tname == "lm_head.i8h" or d_copy.tier == SIOQ_TIER_I8_HEAD:
                    has_i8_head = True
                    hdr_flags |= SIOQ_HDR_FLAG_I8_HEAD
                elif tname == "lm_head.fp4h" or d_copy.tier == SIOQ_TIER_FP4_HEAD:
                    has_fp4_head = True
                    hdr_flags |= SIOQ_HDR_FLAG_FP4_HEAD
                weight_meta.append((
                    tname.encode("utf-8")[:127],
                    int(d_copy.tier),
                    int(d_copy.rows),
                    int(d_copy.cols),
                    int(d_copy.num_experts),
                    int(d_copy.rate_q4),
                    int(d_copy.codebook),
                    int(d_copy.payload_crc32),
                    int(d_copy.data_bytes),
                    int(d_copy.scale_bytes),
                    int(d_copy.aux_bytes),
                ))
                if not quiet:
                    tot_b = int(d_copy.data_bytes + d_copy.scale_bytes + d_copy.aux_bytes)
                    print(f"  [+] {tname:<32} passthrough (tier={d_copy.tier}) size={tot_b/1e6:.1f}MB")

        # Propagate source_sha256 (from input SIOQ or config.json) and compute deterministic v0.6.3 weights_sha256
        src_sha_buf = (ctypes.c_uint8 * 32)()
        has_src_sha = False
        if has_sioq_in and in_reader:
            has_src_sha = bool(lib.sioq_reader_source_sha256(in_reader, src_sha_buf))
        if not has_src_sha and cfg_path.exists():
            dig = hashlib.sha256(cfg_path.read_bytes()).digest()
            ctypes.memmove(src_sha_buf, dig, 32)
            has_src_sha = True
        src_sha_hex = bytes(src_sha_buf).hex() if has_src_sha else ""
        if has_src_sha:
            lib.sioq_writer_set_source_sha256(writer, src_sha_buf)

        wh = hashlib.sha256()
        for item in sorted(weight_meta, key=lambda x: x[0]):
            name_b, tier_v, rows_v, cols_v, nexp_v, rq4_v, cb_v, crc_v, db_v, sb_v, ab_v = item
            wh.update(name_b)
            wh.update(struct.pack("<7I3Q", tier_v, rows_v, cols_v, nexp_v, rq4_v, cb_v, crc_v, db_v, sb_v, ab_v))
        w_sha_bytes = wh.digest()
        w_sha_hex = w_sha_bytes.hex()
        w_sha_buf = (ctypes.c_uint8 * 32).from_buffer_copy(w_sha_bytes)
        lib.sioq_writer_set_weights_sha256(writer, w_sha_buf)
        lib.sioq_writer_set_flags(writer, hdr_flags)

        rc = lib.sioq_writer_finalize(writer)
        if rc != SIOQ_OK:
            raise RuntimeError(f"sioq_writer_finalize failed: {rc}")
    finally:
        lib.sioq_writer_close(writer)
        if gpu_enc is not None:
            gpu_enc.close()
        if in_reader:
            lib.sioq_reader_close(in_reader)

    for item in sorted(in_dir.iterdir()):
        if item.name in ("config.json", "model.safetensors.index.json") or item.name.startswith("."):
            continue
        if item.suffix == ".sioq" or item.name == "sioq.index.json":
            continue
        _safe_symlink(item, out_dir / item.name)

    if idx_json:
        filtered_wm = {k: v for k, v in weight_map.items() if k not in converted_keys}
        new_idx = dict(idx_json)
        new_idx["weight_map"] = filtered_wm
        (out_dir / "model.safetensors.index.json").write_text(json.dumps(new_idx, indent=2) + "\n")

    if cfg_json:
        new_cfg = dict(cfg_json)
        new_cfg["sioq"] = {
            "mode": "sioq",
            "version": "0.6.3",
            "profile": "P1_MIXED",
            "model_mode": "dsv41-v6-mixed",
            "alloc_mode": alloc_mode,
            "histogram": hist_src,
            "hot_cold_split": True,
            "state_bits": state_bits,
            "rotation": "fwht128_2d_signs",
            "codebook": "pop25",
            "num_experts": num_experts,
            "converted_layers": selected_layers,
            "passthrough_tensors": passthrough_names,
            "has_i8_head": has_i8_head,
            "has_fp4_head": has_fp4_head,
            "source_sha256": src_sha_hex,
            "weights_sha256": w_sha_hex,
            "planner_storage_bpw": round(float(alloc["storage_bpw"]), 4),
            "planner_active_bpw": round(float(alloc.get("active_bpw", alloc.get("active_token_weighted_bpw", 0.0))), 4),
            "tensor_pattern": "layers.{L}.ffn.experts.{w1,w3,w2}",
        }
        (out_dir / "config.json").write_text(json.dumps(new_cfg, indent=2) + "\n")

    total_elapsed = time.perf_counter() - t_start
    result: Dict[str, Any] = {
        "mode": "dsv41-v6-mixed",
        "version": "6.3",
        "alloc_mode": alloc_mode,
        "histogram": hist_src,
        "output_dir": str(out_dir),
        "layers": selected_layers,
        "passthrough_tensors": passthrough_names,
        "has_i8_head": has_i8_head,
        "has_fp4_head": has_fp4_head,
        "weights_sha256": w_sha_hex,
        "state_bits": state_bits,
        "gpu_used": gpu_enc is not None,
        "elapsed_s": round(total_elapsed, 3),
        "tensors": summary_tensors,
        "verified": False,
        "shard_count": 0,
    }
    if verify:
        v_info = verify_sioq_container(out_dir, lib_path=lib_path)
        result["verified"] = True
        result["shard_count"] = v_info["shard_count"]
        result["verified_tensor_count"] = v_info["tensor_count"]
        if not quiet:
            print(
                f"  [OK] DeepSeek-V4.1-Flash (dsv41-v6-mixed / {alloc_mode}) verified: "
                f"{v_info['tensor_count']} tensors in {v_info['shard_count']} shard(s), "
                f"total={total_elapsed:.2f}s (CRC32C PASS)"
            )
    return result


# =============================================================================
# 6. Verification & Decode Helpers
# =============================================================================

def verify_sioq_container(
    container_dir: Union[str, Path],
    lib_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Opens a `.sioq` v0.5 container via zero-copy mmap and verifies all CRC32C checksums."""
    lib = load_libsioq(lib_path)
    reader = ctypes.c_void_p()
    rc = lib.sioq_reader_open(str(container_dir).encode("utf-8"), ctypes.byref(reader))
    if rc != SIOQ_OK:
        raise RuntimeError(f"sioq_reader_open failed: {rc}")
    try:
        rc = lib.sioq_reader_verify_all(reader)
        if rc != SIOQ_OK:
            raise RuntimeError(f"sioq_reader_verify_all failed: {rc}")
        t_cnt = int(lib.sioq_reader_tensor_count(reader))
        s_cnt = int(lib.sioq_reader_shard_count(reader))
        prof = int(lib.sioq_reader_profile(reader))
        return {"tensor_count": t_cnt, "shard_count": s_cnt, "profile": prof}
    finally:
        lib.sioq_reader_close(reader)


def decode_sioq_tensor_f32(
    container_dir: Union[str, Path],
    tensor_name: str,
    lib_path: Optional[Union[str, Path]] = None,
) -> Tuple[List[float], Dict[str, Any]]:
    """
    Decodes a P1 trellis or P3 uniform-4b tensor from a `.sioq` v0.5 container back
    to float32 values via `libsioq` for end-to-end SNR / fidelity verification.
    """
    lib = load_libsioq(lib_path)
    reader = ctypes.c_void_p()
    rc = lib.sioq_reader_open(str(container_dir).encode("utf-8"), ctypes.byref(reader))
    if rc != SIOQ_OK:
        raise RuntimeError(f"sioq_reader_open failed: {rc}")
    try:
        desc_ptr = lib.sioq_reader_find_tensor(reader, tensor_name.encode("utf-8"))
        if not desc_ptr:
            raise KeyError(f"Tensor '{tensor_name}' not found in {container_dir}")
        desc = desc_ptr.contents
        p_data = ctypes.c_void_p()
        p_scales = ctypes.c_void_p()
        p_aux = ctypes.c_void_p()
        rc = lib.sioq_reader_tensor_views(
            reader, desc_ptr, ctypes.byref(p_data), ctypes.byref(p_scales), ctypes.byref(p_aux)
        )
        if rc != SIOQ_OK:
            raise RuntimeError(f"sioq_reader_tensor_views failed: {rc}")

        n_elems = desc.rows * desc.cols
        out_w = (ctypes.c_float * n_elems)()

        if desc.tier == SIOQ_TIER_TRELLIS_I8:
            cfg = SioqTrellisCfg(
                rate_q4=desc.rate_q4,
                state_bits=desc.state_bits,
                codebook=desc.codebook,
                open_chain=False,
                max_closures=3,
                scale_override=0.0,
            )
            num_e = int(desc.num_experts) if desc.num_experts > 1 else 1
            per_e_rows = desc.rows // num_e if (num_e > 1 and desc.rows % num_e == 0 and (desc.rows // num_e) % 128 == 0) else desc.rows
            if per_e_rows == desc.rows:
                num_e = 1
            group_bytes = lib.sioq_ring128_group_bytes(desc.rate_q4)
            e_sg_bytes = (per_e_rows // 32) * (desc.cols // 128) * group_bytes
            e_tile_cnt = (per_e_rows // 128) * (desc.cols // 128)
            e_seed_cnt = per_e_rows * (desc.cols // 128)
            e_elems = per_e_rows * desc.cols
            has_seeds = desc.aux_bytes > 0 and bool(p_aux.value)
            out_base = ctypes.addressof(out_w)
            for eid in range(num_e):
                seeds_ptr = (
                    ctypes.cast(p_aux.value + eid * e_seed_cnt * 2, ctypes.POINTER(ctypes.c_uint16))
                    if has_seeds
                    else None
                )
                rc = lib.sioq_trellis_decode_matrix(
                    ctypes.cast(p_data.value + eid * e_sg_bytes, ctypes.POINTER(ctypes.c_uint8)),
                    ctypes.cast(p_scales.value + eid * e_tile_cnt * 2, ctypes.POINTER(ctypes.c_uint16)),
                    seeds_ptr,
                    per_e_rows,
                    desc.cols,
                    ctypes.byref(cfg),
                    desc.rot_seed_left,
                    desc.rot_seed_right,
                    ctypes.cast(out_base + eid * e_elems * 4, ctypes.POINTER(ctypes.c_float)),
                )
                if rc != SIOQ_OK:
                    raise RuntimeError(f"sioq_trellis_decode_matrix failed: {rc}")
        else:
            raise ValueError(f"decode_sioq_tensor_f32 does not decode tier={desc.tier}")

        meta = {
            "rows": desc.rows,
            "cols": desc.cols,
            "num_experts": desc.num_experts,
            "tier": desc.tier,
            "rate_q4": desc.rate_q4,
            "state_bits": desc.state_bits,
            "shard_index": desc.shard_index,
        }
        return list(out_w), meta
    finally:
        lib.sioq_reader_close(reader)


def compute_snr_db(ref: Sequence[float], est: Sequence[float]) -> float:
    sig = sum(x * x for x in ref)
    err = sum((x - y) * (x - y) for x, y in zip(ref, est))
    if err <= 1e-30:
        return 99.0
    return 10.0 * math.log10(sig / err)


# =============================================================================
# 7. CLI Entrypoint
# =============================================================================

def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="SIOQ v0.6 GPU-Accelerated & Streaming safetensors -> .sioq Multi-Shard Converter (v0.5 compat)"
    )
    parser.add_argument("--input", required=True, help="Input .safetensors file or checkpoint directory")
    parser.add_argument("--output", required=True, help="Output directory for .sioq shards & hybrid pack")
    parser.add_argument(
        "--format-version",
        type=int,
        choices=[5, 6, 7, 8],
        default=8,
        help="Container format version (default: 8; 5 for legacy SIOQ0000)",
    )
    parser.add_argument(
        "--mode",
        choices=["generic", "glm53-hybrid", "dsv41-l0", "dsv41-p1", "dsv41-v6-mixed", "pack-model"],
        default="generic",
        help="Conversion mode (default: generic; pack-model supports multi-ABI sm12x/gfx115x/nax)",
    )
    parser.add_argument(
        "--abi",
        choices=["nax", "msimd", "sm12x", "gfx115x"],
        default="sm12x",
        help="Target silicon layout_abi for --mode pack-model (default: sm12x)",
    )
    parser.add_argument(
        "--dense-tier",
        choices=["NVFP4", "E2M3", "Q6_g64", "Q4_g64", "MXFP8", "BF16"],
        default=None,
        help="Override dense/trunk/lm_head tier in --mode pack-model",
    )
    parser.add_argument(
        "--expert-tier",
        choices=["NVFP4", "E2M3", "Q6_g64", "Q4_g64", "MXFP8", "BF16"],
        default=None,
        help="Override routed MoE expert tier in --mode pack-model",
    )
    parser.add_argument(
        "--profile",
        choices=["L0", "P1", "P3", "P1_MIXED"],
        default="P1",
        help="SIOQ quantization profile for generic mode (default: P1)",
    )
    parser.add_argument(
        "--router-histogram",
        default=None,
        help="Path to [40][384] router histogram JSON for v0.6 histogram-guided mixed-tier allocation",
    )
    parser.add_argument("--pair-major", action="store_true", help="Emit [OT/2][IT][2][n] pair-major tiles")
    parser.add_argument("--i8-head", action="store_true", help="Stamp SIOQ permanent I8Head CERT_HEAD flag")
    parser.add_argument("--draft-fp4", action="store_true", help="Stamp Class-A target-exact MXFP4 drafter flag")
    parser.add_argument("--woa-mxfp8-exact", action="store_true", help="Stamp exact wo_a MXFP8 round-trip flag")
    parser.add_argument("--layer-major-hessian", action="store_true", help="Record layer-major Hessian/imatrix calibration")
    parser.add_argument("--fused-sv-fwht", action="store_true", help="Stamp fused sv * FWHT-128 epilogue flag")
    parser.add_argument(
        "--rate",
        type=float,
        choices=sorted(RATE_BPW_TO_Q4.keys()),
        default=3.00,
        help="Quarter-step trellis rate in bpw for P1 (default: 3.00)",
    )
    parser.add_argument(
        "--state-bits",
        type=int,
        choices=[12, 16],
        default=None,
        help="Trellis state bits (default: 16 for dsv41-v6-mixed v0.6.1, 12 otherwise)",
    )
    parser.add_argument(
        "--open-chain",
        "--open-seg",
        dest="open_chain",
        action="store_true",
        help="Use 1-pass per-split-K-segment open chains (+2B seed) instead of closed ring128",
    )
    parser.add_argument(
        "--layers",
        default=None,
        help="Optional layer subset spec (e.g. '3-44', '3', '0,1,15,35-39') for hybrid/smoke runs",
    )
    parser.add_argument(
        "--engram-dir",
        default=None,
        help="Optional DeepSeek-V4.1-Flash Engram directory (engram-l1-r0of1.bin, engram-l14-r0of1.bin)",
    )
    parser.add_argument(
        "--no-engram",
        action="store_true",
        help="Skip Engram table packing in dsv41-l0 mode",
    )
    parser.add_argument(
        "--engram-only",
        action="store_true",
        help="Pack ONLY Engram tables in dsv41-l0 mode",
    )
    parser.add_argument(
        "--engram-max-rows",
        type=int,
        default=0,
        help="Optional row cap for Engram smoke testing (0 = full table)",
    )
    parser.add_argument(
        "--include-mtp",
        dest="include_mtp",
        action="store_true",
        default=None,
        help="Explicitly include MTP expert layers even when --layers subset is specified",
    )
    parser.add_argument(
        "--no-mtp",
        dest="include_mtp",
        action="store_false",
        help="Skip MTP expert layers in dsv41-l0 / dsv41-p1 modes",
    )
    parser.add_argument(
        "--expert-chunk",
        type=int,
        default=32,
        help="Experts dequantized/encoded per streaming chunk (default: 32)",
    )
    parser.add_argument(
        "--shard-gib",
        type=float,
        default=16.0,
        help="Maximum shard size in GiB (<= MTLDevice.maxBufferLength; default: 16.0)",
    )
    parser.add_argument(
        "--gpu",
        dest="use_gpu",
        action="store_true",
        default=None,
        help="Enable Metal GPU encoder (build/libsioq_gpu.dylib; default: auto on Apple Silicon)",
    )
    parser.add_argument(
        "--no-gpu",
        dest="use_gpu",
        action="store_false",
        help="Force CPU libsioq.dylib encoder",
    )
    parser.add_argument(
        "--calib-hessian",
        default=None,
        help="Optional .npz archive containing router-weighted per-layer/expert Hessians H_e",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify CRC32C across all shards after writing",
    )
    parser.add_argument(
        "--lib",
        default=None,
        help="Optional path to libsioq.dylib (defaults to build/libsioq.dylib)",
    )
    parser.add_argument(
        "--gpu-lib",
        default=None,
        help="Optional path to libsioq_gpu.dylib (defaults to build/libsioq_gpu.dylib)",
    )
    parser.add_argument(
        "--metal-dir",
        default=None,
        help="Optional path to Metal shader directory (defaults to metal/)",
    )
    args = parser.parse_args(argv)
    if args.state_bits is None:
        if args.mode == "dsv41-v6-mixed":
            args.state_bits = 12 if (args.use_gpu is True) else SIOQ_STATE_BITS_DEFAULT_V61
        else:
            args.state_bits = 12

    unused_v6_flags = [
        flag
        for flag, active in (
            ("--pair-major", args.pair_major),
            ("--i8-head", args.i8_head),
            ("--draft-fp4", args.draft_fp4),
            ("--woa-mxfp8-exact", args.woa_mxfp8_exact),
            ("--layer-major-hessian", args.layer_major_hessian),
            ("--fused-sv-fwht", args.fused_sv_fwht),
        )
        if active
    ]
    if unused_v6_flags:
        print(
            f"[WARN] Flag(s) {', '.join(unused_v6_flags)} are not yet wired in mode='{args.mode}' "
            "and have no effect on encoded output.",
            file=sys.stderr,
        )

    print(
        f"SIOQ v0.8.1 Converter [mode={args.mode}]: {args.input} -> {args.output} "
        f"[rate={args.rate:.2f}, state={args.state_bits}b, open_chain={args.open_chain}, "
        f"gpu={args.use_gpu}, shard_cap={args.shard_gib} GiB]"
    )

    if args.mode == "pack-model":
        import sioq_pack_model as pack_mod
        pack_mod.pack_safetensors_model_to_sioq(
            input_path=args.input,
            output_dir=args.output,
            abi=args.abi,
            dense_tier=args.dense_tier,
            expert_tier=args.expert_tier,
            shard_gib=args.shard_gib,
            verify=args.verify,
            lib_path=args.lib,
        )
    elif args.mode == "glm53-hybrid":
        convert_glm53_hybrid(
            input_dir=args.input,
            output_dir=args.output,
            rate=args.rate,
            state_bits=args.state_bits,
            open_chain=args.open_chain,
            layers_spec=args.layers,
            shard_gib=args.shard_gib,
            expert_chunk=args.expert_chunk,
            verify=args.verify,
            lib_path=args.lib,
            gpu_lib_path=args.gpu_lib,
            metal_dir=args.metal_dir,
            use_gpu=args.use_gpu,
            calib_hessian=args.calib_hessian,
        )
    elif args.mode in ("dsv41-l0", "dsv41-p1"):
        convert_dsv41(
            input_dir=args.input,
            output_dir=args.output,
            mode=args.mode,
            rate=args.rate,
            state_bits=args.state_bits,
            open_chain=args.open_chain,
            layers_spec=args.layers,
            engram_dir=args.engram_dir,
            no_engram=args.no_engram,
            engram_only=args.engram_only,
            engram_max_rows=args.engram_max_rows,
            include_mtp=args.include_mtp,
            shard_gib=args.shard_gib,
            expert_chunk=args.expert_chunk,
            verify=args.verify,
            lib_path=args.lib,
            gpu_lib_path=args.gpu_lib,
            metal_dir=args.metal_dir,
            use_gpu=args.use_gpu,
            calib_hessian=args.calib_hessian,
        )
    elif args.mode == "dsv41-v6-mixed":
        convert_dsv41_v6_mixed(
            input_dir=args.input,
            output_dir=args.output,
            router_histogram=args.router_histogram,
            alloc_mode="var_hot_v61",
            state_bits=args.state_bits,
            open_chain=args.open_chain,
            layers_spec=args.layers,
            shard_gib=args.shard_gib,
            verify=args.verify,
            lib_path=args.lib,
            gpu_lib_path=args.gpu_lib,
            metal_dir=args.metal_dir,
            use_gpu=args.use_gpu,
            calib_hessian=args.calib_hessian,
        )
    else:
        convert_safetensors_to_sioq(
            input_path=args.input,
            output_dir=args.output,
            profile=args.profile,
            rate=args.rate,
            state_bits=args.state_bits,
            open_chain=args.open_chain,
            shard_gib=args.shard_gib,
            verify=args.verify,
            lib_path=args.lib,
            gpu_lib_path=args.gpu_lib,
            metal_dir=args.metal_dir,
            use_gpu=args.use_gpu,
            calib_hessian=args.calib_hessian,
            format_version=args.format_version,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
