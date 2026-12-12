#!/usr/bin/env python3
"""
SiOQ v0.8 Streaming BF16 -> SIOQ0001 (Hadamard Direct-to-INT8 NAX) Packer for GLM-5.3-Flash.

Streams unquantized BF16 safetensors shards from HuggingFace (or a local directory),
quantizes them on-the-fly on Apple Silicon GPU (MLX) or NumPy CPU, and writes
16 KiB-aligned multi-shard `SIOQ0001` (`SIOQ_ABI_APPLE_NAX`) files with per-tensor
and header `CRC32C` + provenance-independent `weights_sha256`:

  - MoE Routed Experts (43 layers x 288 experts x {gate,up,down}, stacked per layer):
      SIOQ_TIER_HINT4_G16 (24) / SIOQ_SCALE_G128_U4_SUB16 (13) — 4.375 bpw
      1D input-side FWHT-128 + deterministic SplitMix64 signs + sym int4 + per-16
      linear U4 sub-scale (m in 1..16) + per-128 FP16 super-scale (w_i8 = q4 * m).
  - Dense / Attention / Shared Experts / lm_head (K % 128 == 0):
      SIOQ_TIER_A8_PREFILL (17) / SIOQ_SCALE_G128_FP16_HINT (12) — 8.125 bpw
      1D input-side FWHT-128 + deterministic SplitMix64 signs + sym int8 + per-128 FP16 scale.
  - Embedding & MLA kv_b_proj (lookup / bi-directional intact 8-bit):
      SIOQ_TIER_A8_PREFILL (17) / SIOQ_ROT_NONE (0) / SIOQ_SCALE_G128_FP16_HINT (12) — 8.125 bpw
  - Norms / Router / Hyper-Connections / KDA conv+scalars / MTP eh_proj / Vision tower:
      Lossless SIOQ_TIER_NATIVE_BF16 (0) or SIOQ_TIER_NATIVE_FP32 (2).

Peak scratch disk stays bounded via streaming download + immediate deletion after packing.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import hashlib
import json
import math
import mmap
import os
import queue
import shutil
import struct
import sys
import tempfile
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import mlx.core as mx  # type: ignore
except ImportError:
    mx = None  # type: ignore

# =============================================================================
# SIOQ0001 v0.8.0 Binary Format Constants (byte-exact to sioq_format.h / sioq_loader.zig)
# =============================================================================

SIOQ_MAGIC_V8 = 0x31303030514F4953  # b"SIOQ0001" LE
SIOQ_VERSION_MAJOR = 8
SIOQ_VERSION_MINOR = 0
SIOQ_HEADER_BYTES = 256
SIOQ_DESC_BYTES = 256
SIOQ_MAX_NAME_LEN = 128
SIOQ_MAX_SHARDS = 64
SIOQ_PAGE_ALIGN = 16384

SIOQ_PROFILE_P3_INT8_EXACT = 3
SIOQ_ABI_APPLE_NAX = 1

SIOQ_HDR_FLAG_INLINE_NON_EXPERT = 1 << 15
SIOQ_HDR_FLAG_WEIGHTS_SHA256 = 1 << 20

SIOQ_TIER_NATIVE_BF16 = 0
SIOQ_TIER_NATIVE_FP16 = 1
SIOQ_TIER_NATIVE_FP32 = 2
SIOQ_TIER_A8_PREFILL = 17
SIOQ_TIER_HINT4_G16 = 24

SIOQ_ACT_HALF = 0
SIOQ_ACT_BF16 = 1
SIOQ_ACT_INT8_ROT = 2

SIOQ_ROT_NONE = 0
SIOQ_ROT_FWHT128_2D_SIGNS = 1
SIOQ_ROT_HWIDE = 2

SIOQ_SCALE_NONE = 0
SIOQ_SCALE_HI_ROW_F16 = 11
SIOQ_SCALE_G128_FP16_HINT = 12
SIOQ_SCALE_G128_U4_SUB16 = 13
SIOQ_SCALE_HI4_ROW_U4 = 15

# Canonical deterministic SplitMix64 sign seed shared across input-side FWHT-128 projections
SIOQ_HINT_SEED_RIGHT = 0x510C000800000001

_HDR_STRUCT = struct.Struct("<QHHIIIIIQQQQII32s32s32sIIHHHH72s")
_DESC_STRUCT = struct.Struct("<128sIIIIIIHHIIIIQQQQQQQQI16s")
assert _HDR_STRUCT.size == SIOQ_HEADER_BYTES
assert _DESC_STRUCT.size == SIOQ_DESC_BYTES

_COPY_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "processor_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "LICENSE",
    "NOTICE",
)

# =============================================================================
# Hardware-Accelerated Reflected Castagnoli CRC32C (0x82F63B78)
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


_CRC_T0, _CRC_T1, _CRC_T2, _CRC_T3 = _build_crc32c_tables()


def _crc32c_py(data: bytes | bytearray | memoryview, init_crc: int = 0) -> int:
    crc = (~init_crc) & 0xFFFFFFFF
    t0, t1, t2, t3 = _CRC_T0, _CRC_T1, _CRC_T2, _CRC_T3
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


def _load_crc32c():
    here = Path(__file__).resolve().parent
    cands = [
        here / "libcrc32c_hw.dylib",
        here / "libcrc32c_hw.so",
        here.parent / "build" / "libsioq.dylib",
        here.parent / "build" / "libsioq.so",
    ]
    env_lib = os.environ.get("SIOQ_LIB")
    if env_lib:
        cands.insert(0, Path(env_lib))
    for p in cands:
        if not p.is_file():
            continue
        try:
            lib = ctypes.CDLL(str(p))
            fn = lib.sioq_crc32c
            fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
            fn.restype = ctypes.c_uint32
            if fn(ctypes.c_char_p(b"123456789"), 9, 0) == 0xE3069283:

                def _call(data: bytes | bytearray | memoryview, init: int = 0) -> int:
                    if not data:
                        return init & 0xFFFFFFFF
                    if isinstance(data, bytes):
                        return int(fn(ctypes.c_char_p(data), len(data), init & 0xFFFFFFFF))
                    if isinstance(data, memoryview):
                        arr = np.frombuffer(data, dtype=np.uint8)
                        return int(fn(arr.ctypes.data, arr.nbytes, init & 0xFFFFFFFF))
                    buf = (ctypes.c_char * len(data)).from_buffer(data)
                    return int(fn(ctypes.byref(buf), len(data), init & 0xFFFFFFFF))

                return _call
        except Exception:
            continue
    return _crc32c_py


crc32c = _load_crc32c()


# =============================================================================
# Deterministic SplitMix64 Signs & Orthogonal FWHT-128 Quantizers (MLX / NumPy)
# =============================================================================


def splitmix_signs_np(seed: int, n: int) -> np.ndarray:
    z = seed & 0xFFFFFFFFFFFFFFFF
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        z = (z + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        x = z
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        x = x ^ (x >> 31)
        out[i] = -1.0 if (x & 1) else 1.0
    return out


def make_h_pow2_np(w: int) -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < w:
        h = np.block([[h, h], [h, -h]])
    return (h / math.sqrt(float(w))).astype(np.float32)


def make_h128_np() -> np.ndarray:
    return make_h_pow2_np(128)


def rot_wide_width(cols: int) -> int:
    w = 4096
    while w > 128 and (w > cols or (cols % w) != 0):
        w >>= 1
    return w


class HintQuantizer:
    def __init__(self, use_mlx: bool = True, max_k: int = 16384) -> None:
        self.use_mlx = bool(use_mlx and mx is not None)
        self.h128_np = make_h128_np()
        self._hwide_np: Dict[int, np.ndarray] = {128: self.h128_np}
        self._hwide_mx: Dict[int, Any] = {}
        self.signs_np = splitmix_signs_np(SIOQ_HINT_SEED_RIGHT, max_k)
        if self.use_mlx:
            self.h128_mx = mx.array(self.h128_np, dtype=mx.float32)
            self._hwide_mx[128] = self.h128_mx
            self.signs_mx = mx.array(self.signs_np, dtype=mx.float32)
            self.m16_mx = mx.arange(1, 17, dtype=mx.float32).reshape(1, 1, 1, 1, 16)
            mx.eval(self.h128_mx, self.signs_mx, self.m16_mx)

    def _get_hwide_np(self, w: int) -> np.ndarray:
        if w not in self._hwide_np:
            self._hwide_np[w] = make_h_pow2_np(w)
        return self._hwide_np[w]

    def _get_hwide_mx(self, w: int):
        if w not in self._hwide_mx:
            arr = mx.array(self._get_hwide_np(w), dtype=mx.float32)
            mx.eval(arr)
            self._hwide_mx[w] = arr
        return self._hwide_mx[w]

    def _to_f32_mx(self, raw_bytes: memoryview, dtype: str, shape: Tuple[int, ...]):
        if dtype == "BF16":
            arr_u16 = np.frombuffer(raw_bytes, dtype=np.uint16).reshape(shape)
            return mx.array(arr_u16, dtype=mx.uint16).view(mx.bfloat16).astype(mx.float32)
        if dtype == "F16":
            arr_f16 = np.frombuffer(raw_bytes, dtype=np.float16).reshape(shape)
            return mx.array(arr_f16, dtype=mx.float16).astype(mx.float32)
        if dtype == "F32":
            arr_f32 = np.frombuffer(raw_bytes, dtype=np.float32).reshape(shape)
            return mx.array(arr_f32, dtype=mx.float32)
        raise ValueError(f"Unsupported float dtype: {dtype}")

    def _to_f32_np(self, raw_bytes: memoryview, dtype: str, shape: Tuple[int, ...]) -> np.ndarray:
        if dtype == "BF16":
            u16 = np.frombuffer(raw_bytes, dtype=np.uint16).reshape(shape)
            u32 = u16.astype(np.uint32) << 16
            return u32.view(np.float32)
        if dtype == "F16":
            return np.frombuffer(raw_bytes, dtype=np.float16).reshape(shape).astype(np.float32)
        if dtype == "F32":
            return np.frombuffer(raw_bytes, dtype=np.float32).reshape(shape).copy()
        raise ValueError(f"Unsupported float dtype: {dtype}")

    def quant_hint4(self, raw_bytes: memoryview, dtype: str, rows: int, cols: int) -> Tuple[bytes, bytes, bytes]:
        """Quantize [rows, cols] -> (codes_u8 [R, K/2], scales_f16 [R, K/128], aux_u8 [R, K/32])."""
        assert cols % 128 == 0
        nb = cols // 128
        if self.use_mlx:
            w = self._to_f32_mx(raw_bytes, dtype, (rows, cols))
            signs = self.signs_mx[:cols]
            x = (w * signs).reshape(rows, nb, 128) @ self.h128_mx
            amax = mx.max(mx.abs(x), axis=-1, keepdims=True)
            sup_f16 = mx.where(amax > 1e-12, amax / 112.0, 1.0).astype(mx.float16)
            sup = sup_f16.astype(mx.float32)
            sub = x.reshape(rows, nb, 8, 16)
            sup_e = sup[:, :, :, None]
            step = sup_e[..., None] * self.m16_mx
            inv_step = mx.where(step > 1e-20, 1.0 / step, 0.0)
            q = mx.clip(mx.round(sub[..., None] * inv_step), -7.0, 7.0)
            rec = q * step
            err = mx.sum((sub[..., None] - rec) ** 2, axis=-2)
            best_c = mx.argmin(err, axis=-1).astype(mx.uint8)
            best_m = (best_c.astype(mx.float32) + 1.0)[..., None]
            best_step = sup_e * best_m
            best_inv = mx.where(best_step > 1e-20, 1.0 / best_step, 0.0)
            best_q = mx.clip(mx.round(sub * best_inv), -7.0, 7.0).astype(mx.int8)
            q_u4 = (best_q + 8).astype(mx.uint8).reshape(rows, cols // 2, 2)
            codes = q_u4[..., 0] | (q_u4[..., 1] << 4)
            c_u4 = best_c.reshape(rows, cols // 32, 2)
            subs = c_u4[..., 0] | (c_u4[..., 1] << 4)
            scales = sup_f16.squeeze(-1)
            mx.eval(codes, scales, subs)
            return (
                np.array(codes, copy=False).tobytes(),
                np.array(scales, copy=False).tobytes(),
                np.array(subs, copy=False).tobytes(),
            )
        w = self._to_f32_np(raw_bytes, dtype, (rows, cols))
        x = (w * self.signs_np[:cols]).reshape(rows, nb, 128) @ self.h128_np
        amax = np.max(np.abs(x), axis=-1, keepdims=True)
        sup_f16 = np.where(amax > 1e-12, amax / 112.0, 1.0).astype(np.float16)
        sup = sup_f16.astype(np.float32)
        sub = x.reshape(rows, nb, 8, 16)
        sup_e = sup[:, :, :, None]
        m = np.arange(1, 17, dtype=np.float32).reshape(1, 1, 1, 1, 16)
        step = sup_e[..., None] * m
        inv_step = np.where(step > 1e-20, 1.0 / step, 0.0)
        q = np.clip(np.rint(sub[..., None] * inv_step), -7.0, 7.0)
        err = np.sum((sub[..., None] - q * step) ** 2, axis=-2)
        best_c = np.argmin(err, axis=-1).astype(np.uint8)
        best_m = (best_c.astype(np.float32) + 1.0)[..., None]
        best_step = sup_e * best_m
        best_inv = np.where(best_step > 1e-20, 1.0 / best_step, 0.0)
        best_q = np.clip(np.rint(sub * best_inv), -7.0, 7.0).astype(np.int8)
        q_u4 = (best_q + 8).astype(np.uint8).reshape(rows, cols // 2, 2)
        codes = q_u4[..., 0] | (q_u4[..., 1] << 4)
        c_u4 = best_c.reshape(rows, cols // 32, 2)
        subs = c_u4[..., 0] | (c_u4[..., 1] << 4)
        return codes.tobytes(), sup_f16.squeeze(-1).tobytes(), subs.tobytes()

    def quant_hi4_row_u4(
        self, raw_bytes: memoryview, dtype: str, rows: int, cols: int, mse_clip: bool = True
    ) -> Tuple[bytes, bytes, bytes]:
        """SiOQ v0.9.0 HI4_ROW_U4: MSE-clipped per-row FP16 super + per-16 U4 sub.
        Returns (codes_u8 [R, K/2], super_f16 [R], subs_u8 [R, K/32])."""
        assert cols % 128 == 0
        nb = cols // 128
        alphas = (1.00, 0.94, 0.88, 0.82, 0.76, 0.70, 0.64) if mse_clip else (1.00,)
        if self.use_mlx:
            w = self._to_f32_mx(raw_bytes, dtype, (rows, cols))
            x = ((w * self.signs_mx[:cols]).reshape(rows, nb, 128) @ self.h128_mx).reshape(rows, cols)
            amax = mx.max(mx.abs(x), axis=-1, keepdims=True)  # [R, 1]
            sup0 = mx.where(amax > 1e-12, amax / 112.0, 1.0)
            sub = x.reshape(rows, cols // 16, 16)  # [R, K/16, 16]
            m16 = self.m16_mx.reshape(1, 1, 1, 16)

            def _eval_alpha(sup_cand_f16):
                sup_f32 = sup_cand_f16.astype(mx.float32)[:, :, None, None]  # [R, 1, 1, 1]
                step = sup_f32 * m16
                inv_step = mx.where(step > 1e-20, 1.0 / step, 0.0)
                q = mx.clip(mx.round(sub[..., None] * inv_step), -7.0, 7.0)
                err_sb = mx.sum((sub[..., None] - q * step) ** 2, axis=-2)  # [R, K/16, 16]
                return mx.sum(mx.min(err_sb, axis=-1), axis=-1)  # [R]

            best_sup_f16 = sup0.astype(mx.float16)
            if mse_clip:
                best_err = mx.full((rows,), 1e30, dtype=mx.float32)
                best_al = mx.ones((rows, 1), dtype=mx.float32)
                for al in alphas:
                    cand = (sup0 * al).astype(mx.float16)
                    cand_ok = cand.astype(mx.float32) > 1e-12
                    err = mx.where(cand_ok.squeeze(-1), _eval_alpha(cand), 1e30)
                    better = err < best_err
                    best_err = mx.where(better, err, best_err)
                    best_sup_f16 = mx.where(better[:, None], cand, best_sup_f16)
                    best_al = mx.where(better[:, None], al, best_al)
                for delta in (-0.03, 0.03):
                    al_r = mx.clip(best_al + delta, 0.55, 1.00)
                    cand = (sup0 * al_r).astype(mx.float16)
                    cand_ok = cand.astype(mx.float32) > 1e-12
                    err = mx.where(cand_ok.squeeze(-1), _eval_alpha(cand), 1e30)
                    better = err < best_err
                    best_err = mx.where(better, err, best_err)
                    best_sup_f16 = mx.where(better[:, None], cand, best_sup_f16)

            sup_f32 = best_sup_f16.astype(mx.float32)[:, :, None, None]
            step = sup_f32 * m16
            inv_step = mx.where(step > 1e-20, 1.0 / step, 0.0)
            q = mx.clip(mx.round(sub[..., None] * inv_step), -7.0, 7.0)
            err_sb = mx.sum((sub[..., None] - q * step) ** 2, axis=-2)
            best_c = mx.argmin(err_sb, axis=-1).astype(mx.uint8)  # [R, K/16]
            best_m = (best_c.astype(mx.float32) + 1.0)[..., None]
            best_step = best_sup_f16.astype(mx.float32)[:, :, None] * best_m
            best_inv = mx.where(best_step > 1e-20, 1.0 / best_step, 0.0)
            best_q = mx.clip(mx.round(sub * best_inv), -7.0, 7.0).astype(mx.int8)
            q_u4 = (best_q + 8).astype(mx.uint8).reshape(rows, cols // 2, 2)
            codes = q_u4[..., 0] | (q_u4[..., 1] << 4)
            c_u4 = best_c.reshape(rows, cols // 32, 2)
            subs = c_u4[..., 0] | (c_u4[..., 1] << 4)
            sup_1d = best_sup_f16.squeeze(-1)
            mx.eval(codes, sup_1d, subs)
            return (
                np.array(codes, copy=False).tobytes(),
                np.array(sup_1d, copy=False).tobytes(),
                np.array(subs, copy=False).tobytes(),
            )

        w = self._to_f32_np(raw_bytes, dtype, (rows, cols))
        x = ((w * self.signs_np[:cols]).reshape(rows, nb, 128) @ self.h128_np).reshape(rows, cols)
        amax = np.max(np.abs(x), axis=-1, keepdims=True)
        sup0 = np.where(amax > 1e-12, amax / 112.0, 1.0)
        sub = x.reshape(rows, cols // 16, 16)
        m16 = np.arange(1, 17, dtype=np.float32).reshape(1, 1, 1, 16)

        def _eval_np(cand_f16):
            sf = cand_f16.astype(np.float32)[:, :, None, None]
            st = sf * m16
            inv = np.where(st > 1e-20, 1.0 / st, 0.0)
            qv = np.clip(np.rint(sub[..., None] * inv), -7.0, 7.0)
            er = np.sum((sub[..., None] - qv * st) ** 2, axis=-2)
            return np.sum(np.min(er, axis=-1), axis=-1)

        best_sup_f16 = sup0.astype(np.float16)
        if mse_clip:
            best_err = np.full((rows,), 1e30, dtype=np.float64)
            best_al = np.ones((rows, 1), dtype=np.float32)
            for al in alphas:
                cand = (sup0 * al).astype(np.float16)
                err = np.where(cand.astype(np.float32).squeeze(-1) > 1e-12, _eval_np(cand), 1e30)
                better = err < best_err
                best_err = np.where(better, err, best_err)
                best_sup_f16 = np.where(better[:, None], cand, best_sup_f16)
                best_al = np.where(better[:, None], al, best_al)
            for delta in (-0.03, 0.03):
                cand = (sup0 * np.clip(best_al + delta, 0.55, 1.00)).astype(np.float16)
                err = np.where(cand.astype(np.float32).squeeze(-1) > 1e-12, _eval_np(cand), 1e30)
                better = err < best_err
                best_err = np.where(better, err, best_err)
                best_sup_f16 = np.where(better[:, None], cand, best_sup_f16)

        sf = best_sup_f16.astype(np.float32)[:, :, None, None]
        st = sf * m16
        inv = np.where(st > 1e-20, 1.0 / st, 0.0)
        qv = np.clip(np.rint(sub[..., None] * inv), -7.0, 7.0)
        er = np.sum((sub[..., None] - qv * st) ** 2, axis=-2)
        best_c = np.argmin(er, axis=-1).astype(np.uint8)
        best_m = (best_c.astype(np.float32) + 1.0)[..., None]
        best_step = best_sup_f16.astype(np.float32)[:, :, None] * best_m
        best_inv = np.where(best_step > 1e-20, 1.0 / best_step, 0.0)
        best_q = np.clip(np.rint(sub * best_inv), -7.0, 7.0).astype(np.int8)
        q_u4 = (best_q + 8).astype(np.uint8).reshape(rows, cols // 2, 2)
        codes = q_u4[..., 0] | (q_u4[..., 1] << 4)
        c_u4 = best_c.reshape(rows, cols // 32, 2)
        subs = c_u4[..., 0] | (c_u4[..., 1] << 4)
        return codes.tobytes(), best_sup_f16.squeeze(-1).tobytes(), subs.tobytes()

    def quant_hi8_row(
        self, raw_bytes: memoryview, dtype: str, rows: int, cols: int, wide: bool = False
    ) -> Tuple[bytes, bytes, int]:
        """SiOQ v0.9.0 HI8_ROW: ROT_H128 or ROT_HWIDE + per-row FP16 scale.
        Returns (data_i8 [R, K], scales_f16 [R], rot_mode)."""
        assert cols % 128 == 0
        rw = rot_wide_width(cols) if wide else 128
        rot_mode = SIOQ_ROT_HWIDE if rw > 128 else SIOQ_ROT_FWHT128_2D_SIGNS
        nb = cols // rw
        chunk_rows = 4096 if rows > 4096 else rows
        row_stride = cols * (2 if dtype in ("BF16", "F16") else 4)
        data_parts: List[bytes] = []
        scale_parts: List[bytes] = []
        for r0 in range(0, rows, chunk_rows):
            rc = min(chunk_rows, rows - r0)
            sub_mv = raw_bytes[r0 * row_stride : (r0 + rc) * row_stride]
            if self.use_mlx:
                w = self._to_f32_mx(sub_mv, dtype, (rc, cols))
                hmat = self._get_hwide_mx(rw)
                x = ((w * self.signs_mx[:cols]).reshape(rc, nb, rw) @ hmat).reshape(rc, cols)
                amax = mx.max(mx.abs(x), axis=-1, keepdims=True)
                s_f16 = mx.where(amax > 1e-12, amax / 127.0, 1.0).astype(mx.float16)
                s_f32 = s_f16.astype(mx.float32)
                inv_s = mx.where(s_f32 > 1e-20, 1.0 / s_f32, 0.0)
                q = mx.clip(mx.round(x * inv_s), -127.0, 127.0).astype(mx.int8)
                sc = s_f16.squeeze(-1)
                mx.eval(q, sc)
                data_parts.append(np.array(q, copy=False).tobytes())
                scale_parts.append(np.array(sc, copy=False).tobytes())
            else:
                w = self._to_f32_np(sub_mv, dtype, (rc, cols))
                hmat = self._get_hwide_np(rw)
                x = ((w * self.signs_np[:cols]).reshape(rc, nb, rw) @ hmat).reshape(rc, cols)
                amax = np.max(np.abs(x), axis=-1, keepdims=True)
                s_f16 = np.where(amax > 1e-12, amax / 127.0, 1.0).astype(np.float16)
                s_f32 = s_f16.astype(np.float32)
                inv_s = np.where(s_f32 > 1e-20, 1.0 / s_f32, 0.0)
                q = np.clip(np.rint(x * inv_s), -127.0, 127.0).astype(np.int8)
                data_parts.append(q.tobytes())
                scale_parts.append(s_f16.squeeze(-1).tobytes())
        return b"".join(data_parts), b"".join(scale_parts), rot_mode

    def quant_hint8(
        self, raw_bytes: memoryview, dtype: str, rows: int, cols: int, rotate: bool
    ) -> Tuple[bytes, bytes]:
        """Quantize [rows, cols] -> (data_i8 [R, K], scales_f16 [R, K/128])."""
        assert cols % 128 == 0
        nb = cols // 128
        # Chunk large matrices (embed_tokens / lm_head: 154880 x 4096) to bound GPU memory < 256 MiB
        chunk_rows = 8192 if rows > 8192 else rows
        row_stride = cols * (2 if dtype in ("BF16", "F16") else 4)
        data_parts: List[bytes] = []
        scale_parts: List[bytes] = []
        for r0 in range(0, rows, chunk_rows):
            rc = min(chunk_rows, rows - r0)
            sub_mv = raw_bytes[r0 * row_stride : (r0 + rc) * row_stride]
            try:
                if self.use_mlx:
                    w = self._to_f32_mx(sub_mv, dtype, (rc, cols))
                    if rotate:
                        x = (w * self.signs_mx[:cols]).reshape(rc, nb, 128) @ self.h128_mx
                    else:
                        x = w.reshape(rc, nb, 128)
                    amax = mx.max(mx.abs(x), axis=-1, keepdims=True)
                    s_f16 = mx.where(amax > 1e-12, amax / 127.0, 1.0).astype(mx.float16)
                    s_f32 = s_f16.astype(mx.float32)
                    inv_s = mx.where(s_f32 > 1e-20, 1.0 / s_f32, 0.0)
                    q = mx.clip(mx.round(x * inv_s), -127.0, 127.0).astype(mx.int8).reshape(rc, cols)
                    sc = s_f16.squeeze(-1)
                    mx.eval(q, sc)
                    data_parts.append(np.array(q, copy=False).tobytes())
                    scale_parts.append(np.array(sc, copy=False).tobytes())
                else:
                    w = self._to_f32_np(sub_mv, dtype, (rc, cols))
                    if rotate:
                        x = (w * self.signs_np[:cols]).reshape(rc, nb, 128) @ self.h128_np
                    else:
                        x = w.reshape(rc, nb, 128)
                    amax = np.max(np.abs(x), axis=-1, keepdims=True)
                    s_f16 = np.where(amax > 1e-12, amax / 127.0, 1.0).astype(np.float16)
                    s_f32 = s_f16.astype(np.float32)
                    inv_s = np.where(s_f32 > 1e-20, 1.0 / s_f32, 0.0)
                    q = np.clip(np.rint(x * inv_s), -127.0, 127.0).astype(np.int8).reshape(rc, cols)
                    data_parts.append(q.tobytes())
                    scale_parts.append(s_f16.squeeze(-1).tobytes())
            finally:
                sub_mv.release()
        return b"".join(data_parts), b"".join(scale_parts)


# =============================================================================
# Streaming Multi-Shard SIOQ0001 Writer (16 KiB-aligned, CRC32C, weights_sha256)
# =============================================================================


def align_up(v: int, a: int = SIOQ_PAGE_ALIGN) -> int:
    return (v + a - 1) & ~(a - 1)


class SioqMultiShardWriter:
    def __init__(self, out_dir: Path, max_shard_bytes: int = 15 * (1 << 30), version_major: int = SIOQ_VERSION_MAJOR) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.max_shard_bytes = max_shard_bytes
        self.version_major = version_major
        self.shard_files: List[Path] = []
        self.shard_payload_bytes: List[int] = []
        self.cur_shard: int = -1
        self.cur_fh = None
        self.cur_off: int = 0
        self.descs: List[Dict[str, Any]] = []
        self.index_meta: Dict[str, Any] = {}
        self.total_params: int = 0
        self.total_payload_bytes: int = 0
        self._open_new_shard()

    def _open_new_shard(self) -> None:
        if self.cur_fh is not None:
            # Pad previous shard to 16 KiB boundary before closing
            pad = align_up(self.cur_off) - self.cur_off
            if pad:
                self.cur_fh.write(b"\x00" * pad)
                self.cur_off += pad
            self.shard_payload_bytes.append(self.cur_off - SIOQ_PAGE_ALIGN)
            self.cur_fh.close()
        self.cur_shard += 1
        if self.cur_shard >= SIOQ_MAX_SHARDS:
            raise RuntimeError(f"Exceeded SIOQ_MAX_SHARDS ({SIOQ_MAX_SHARDS})")
        path = self.out_dir / f"model-{self.cur_shard:05d}.sioq"
        self.shard_files.append(path)
        self.cur_fh = open(path, "wb")
        # Reserve 16 KiB header page (actual 256B header finalized at end)
        self.cur_fh.write(b"\x00" * SIOQ_PAGE_ALIGN)
        self.cur_off = SIOQ_PAGE_ALIGN

    def _write_aligned(self, buf: bytes | memoryview) -> Tuple[int, int]:
        if not buf:
            return 0, 0
        pad = align_up(self.cur_off) - self.cur_off
        if pad:
            self.cur_fh.write(b"\x00" * pad)
            self.cur_off += pad
        off = self.cur_off
        self.cur_fh.write(buf)
        n = len(buf)
        self.cur_off += n
        return off, n

    def add_tensor(
        self,
        *,
        name: str,
        tier: int,
        act_mode: int,
        rotation: int,
        scale_mode: int,
        rate_q4: int,
        rows: int,
        cols: int,
        num_experts: int,
        rot_seed_right: int,
        data: bytes | memoryview,
        scales: bytes | memoryview = b"",
        aux: bytes | memoryview = b"",
        orig_dtype: str = "BF16",
        orig_shape: Optional[List[int]] = None,
        params: int = 0,
    ) -> None:
        name_b = name.encode("utf-8")
        if len(name_b) >= SIOQ_MAX_NAME_LEN:
            raise ValueError(f"Tensor name too long ({len(name_b)} >= {SIOQ_MAX_NAME_LEN}): {name}")

        need = (
            align_up(len(data))
            + (align_up(len(scales)) if scales else 0)
            + (align_up(len(aux)) if aux else 0)
        )
        # Keep shard 0 slightly below max_shard_bytes so tensor descriptor table fits cleanly
        reserve0 = min(16 * 1024 * 1024, self.max_shard_bytes // 8)
        cap = self.max_shard_bytes - (reserve0 if self.cur_shard == 0 else 0)
        if self.cur_off > SIOQ_PAGE_ALIGN and self.cur_off + need > cap:
            self._open_new_shard()

        d_off, d_len = self._write_aligned(data)
        s_off, s_len = self._write_aligned(scales)
        a_off, a_len = self._write_aligned(aux)

        crc = 0
        if d_len:
            crc = crc32c(data, crc)
        if s_len:
            crc = crc32c(scales, crc)
        if a_len:
            crc = crc32c(aux, crc)

        # Streaming per-tensor hash contribution for provenance-independent weights_sha256
        th = hashlib.sha256()
        th.update(name_b)
        th.update(struct.pack("<IIIIIIQ", tier, rotation, scale_mode, rows, cols, num_experts, rot_seed_right))
        if d_len:
            th.update(data)
        if s_len:
            th.update(scales)
        if a_len:
            th.update(aux)

        self.descs.append(
            {
                "name": name,
                "shard_index": self.cur_shard,
                "tier": tier,
                "act_mode": act_mode,
                "rotation": rotation,
                "scale_mode": scale_mode,
                "codebook": 0,
                "rate_q4": rate_q4,
                "state_bits": 0,
                "rows": rows,
                "cols": cols,
                "num_experts": num_experts,
                "split_k_groups": 1,
                "data_offset": d_off,
                "data_bytes": d_len,
                "scale_offset": s_off,
                "scale_bytes": s_len,
                "aux_offset": a_off,
                "aux_bytes": a_len,
                "rot_seed_left": 0,
                "rot_seed_right": rot_seed_right,
                "payload_crc32": crc,
                "tensor_sha256": th.digest(),
                "orig_dtype": orig_dtype,
                "orig_shape": orig_shape or ([rows, cols] if cols > 1 else [rows]),
            }
        )
        self.total_params += params
        self.total_payload_bytes += d_len + s_len + a_len

    def finalize(self) -> Dict[str, Any]:
        # Close active shard
        if self.cur_fh is not None:
            pad = align_up(self.cur_off) - self.cur_off
            if pad:
                self.cur_fh.write(b"\x00" * pad)
                self.cur_off += pad
            self.shard_payload_bytes.append(self.cur_off - SIOQ_PAGE_ALIGN)
            self.cur_fh.close()
            self.cur_fh = None

        shard_count = len(self.shard_files)
        tensor_count = len(self.descs)

        # Canonical provenance-independent weights_sha256 sorted by tensor name
        wh = hashlib.sha256()
        for d in sorted(self.descs, key=lambda x: x["name"]):
            wh.update(d["tensor_sha256"])
        weights_sha256 = wh.digest()

        # Pack descriptor table
        table_chunks: List[bytes] = []
        for d in self.descs:
            nb = d["name"].encode("utf-8")
            name_padded = nb + b"\x00" * (SIOQ_MAX_NAME_LEN - len(nb))
            table_chunks.append(
                _DESC_STRUCT.pack(
                    name_padded,
                    d["shard_index"],
                    d["tier"],
                    d["act_mode"],
                    d["rotation"],
                    d["scale_mode"],
                    d["codebook"],
                    d["rate_q4"],
                    d["state_bits"],
                    d["rows"],
                    d["cols"],
                    d["num_experts"],
                    d["split_k_groups"],
                    d["data_offset"],
                    d["data_bytes"],
                    d["scale_offset"],
                    d["scale_bytes"],
                    d["aux_offset"],
                    d["aux_bytes"],
                    d["rot_seed_left"],
                    d["rot_seed_right"],
                    d["payload_crc32"],
                    b"\x00" * 16,
                )
            )
        table_bytes = b"".join(table_chunks)

        # Append descriptor table to shard 0 at 16 KiB alignment and pad shard 0 to 16 KiB
        sh0 = self.shard_files[0]
        with open(sh0, "r+b") as f0:
            f0.seek(0, os.SEEK_END)
            end0 = f0.tell()
            table_off = align_up(end0)
            if table_off > end0:
                f0.write(b"\x00" * (table_off - end0))
            f0.write(table_bytes)
            end_after = f0.tell()
            pad_end = align_up(end_after) - end_after
            if pad_end:
                f0.write(b"\x00" * pad_end)

        flags = SIOQ_HDR_FLAG_INLINE_NON_EXPERT | SIOQ_HDR_FLAG_WEIGHTS_SHA256
        zeros32 = b"\x00" * 32
        zeros72 = b"\x00" * 72

        for si, sh_path in enumerate(self.shard_files):
            hdr_no_crc = _HDR_STRUCT.pack(
                SIOQ_MAGIC_V8,
                self.version_major,
                SIOQ_VERSION_MINOR,
                SIOQ_HEADER_BYTES,
                SIOQ_PROFILE_P3_INT8_EXACT,
                si,
                shard_count,
                tensor_count if si == 0 else 0,
                self.max_shard_bytes,
                table_off if si == 0 else 0,
                SIOQ_PAGE_ALIGN,
                self.shard_payload_bytes[si],
                flags,
                0,
                zeros32,
                weights_sha256,
                zeros32,
                SIOQ_ABI_APPLE_NAX,
                SIOQ_PAGE_ALIGN,
                16,
                32,
                64,
                0,
                zeros72,
            )
            hcrc = crc32c(hdr_no_crc, 0)
            hdr = _HDR_STRUCT.pack(
                SIOQ_MAGIC_V8,
                self.version_major,
                SIOQ_VERSION_MINOR,
                SIOQ_HEADER_BYTES,
                SIOQ_PROFILE_P3_INT8_EXACT,
                si,
                shard_count,
                tensor_count if si == 0 else 0,
                self.max_shard_bytes,
                table_off if si == 0 else 0,
                SIOQ_PAGE_ALIGN,
                self.shard_payload_bytes[si],
                flags,
                hcrc,
                zeros32,
                weights_sha256,
                zeros32,
                SIOQ_ABI_APPLE_NAX,
                SIOQ_PAGE_ALIGN,
                16,
                32,
                64,
                0,
                zeros72,
            )
            with open(sh_path, "r+b") as fh:
                fh.seek(0)
                fh.write(hdr)

        total_file_bytes = sum(p.stat().st_size for p in self.shard_files)
        eff_bpw_payload = (self.total_payload_bytes * 8.0) / max(1, self.total_params)
        eff_bpw_file = (total_file_bytes * 8.0) / max(1, self.total_params)

        summary = {
            "format": "SIOQ0001",
            "version": f"0.{self.version_major}.0",
            "layout_abi": "nax",
            "payload_align_bytes": SIOQ_PAGE_ALIGN,
            "shard_count": shard_count,
            "tensor_count": tensor_count,
            "total_params": self.total_params,
            "total_payload_bytes": self.total_payload_bytes,
            "total_file_bytes": total_file_bytes,
            "total_gib": total_file_bytes / (1024.0 ** 3),
            "effective_bpw_payload": eff_bpw_payload,
            "effective_bpw_file": eff_bpw_file,
            "weights_sha256": weights_sha256.hex(),
            "rot_seed_right": f"0x{SIOQ_HINT_SEED_RIGHT:016x}",
            "shards": [p.name for p in self.shard_files],
        }
        index_obj = {
            "metadata": summary,
            "tensors": {
                d["name"]: {
                    "shard": f"model-{d['shard_index']:05d}.sioq",
                    "tier": d["tier"],
                    "rotation": d["rotation"],
                    "scale_mode": d["scale_mode"],
                    "rows": d["rows"],
                    "cols": d["cols"],
                    "num_experts": d["num_experts"],
                    "orig_dtype": d["orig_dtype"],
                    "orig_shape": d["orig_shape"],
                }
                for d in self.descs
            },
        }
        (self.out_dir / "model.sioq.index.json").write_text(
            json.dumps(index_obj, indent=2) + "\n", encoding="utf-8"
        )
        return summary


# =============================================================================
# Verification Reader (matches sioq_loader.zig byte-for-byte)
# =============================================================================


def verify_sioq_dir(out_dir: Path) -> Tuple[int, int, str]:
    sh0 = out_dir / "model-00000.sioq"
    with open(sh0, "rb") as f0:
        mm0 = mmap.mmap(f0.fileno(), 0, access=mmap.ACCESS_READ)
    try:
        hdr0 = _HDR_STRUCT.unpack_from(mm0, 0)
        magic, vmaj, vmin, hbytes, prof, si, scnt, tcnt, msh, toff, poff, pbytes, flags, hcrc = hdr0[:14]
        assert magic == SIOQ_MAGIC_V8, f"Bad magic: {hex(magic)}"
        assert vmaj in (8, 9) and hbytes == 256
        tmp = bytearray(mm0[:256])
        struct.pack_into("<I", tmp, 68, 0)
        assert crc32c(tmp, 0) == hcrc, "Shard 0 header CRC mismatch"
        weights_sha = hdr0[15].hex()

        maps = [mm0]
        fhs = [f0]
        for s in range(1, scnt):
            fp = open(out_dir / f"model-{s:05d}.sioq", "rb")
            mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
            hs = _HDR_STRUCT.unpack_from(mm, 0)
            tmp_s = bytearray(mm[:256])
            struct.pack_into("<I", tmp_s, 68, 0)
            assert crc32c(tmp_s, 0) == hs[13], f"Shard {s} header CRC mismatch"
            assert hs[5] == s and hs[6] == scnt
            maps.append(mm)
            fhs.append(fp)

        for ti in range(tcnt):
            d = _DESC_STRUCT.unpack_from(mm0, toff + ti * SIOQ_DESC_BYTES)
            name = d[0].split(b"\x00", 1)[0].decode("utf-8")
            s_idx = d[1]
            d_off, d_len, s_off, s_len, a_off, a_len = d[13], d[14], d[15], d[16], d[17], d[18]
            expected_crc = d[21]
            mm = maps[s_idx]
            crc = 0
            if d_len:
                assert (d_off & (SIOQ_PAGE_ALIGN - 1)) == 0, f"{name} data unaligned"
                crc = crc32c(memoryview(mm)[d_off : d_off + d_len], crc)
            if s_len:
                assert (s_off & (SIOQ_PAGE_ALIGN - 1)) == 0, f"{name} scale unaligned"
                crc = crc32c(memoryview(mm)[s_off : s_off + s_len], crc)
            if a_len:
                assert (a_off & (SIOQ_PAGE_ALIGN - 1)) == 0, f"{name} aux unaligned"
                crc = crc32c(memoryview(mm)[a_off : a_off + a_len], crc)
            assert crc == expected_crc, f"CRC mismatch on tensor {name}: got {crc:#x}, want {expected_crc:#x}"

        for mm in maps[1:]:
            mm.close()
        for fp in fhs[1:]:
            fp.close()
        return scnt, tcnt, weights_sha
    finally:
        mm0.close()


# =============================================================================
# Tensor Classification & Streaming Safetensors Reader
# =============================================================================


def classify_tensor(name: str, shape: List[int]) -> str:
    """Return one of: 'moe_expert', 'int8_unrot', 'hint8', 'native'."""
    if name.startswith("model.visual.") or name.startswith("visual."):
        return "native"
    if ".mlp.experts." in name and name.endswith(".weight"):
        return "moe_expert"
    if len(shape) != 2 or not name.endswith(".weight"):
        return "native"
    # Norms, routers, MTP eh_proj stay lossless BF16/FP32
    if name.endswith(".mlp.gate.weight") or name.endswith(".eh_proj.weight"):
        return "native"
    if name == "model.language_model.embed_tokens.weight" or name.endswith(".self_attn.kv_b_proj.weight"):
        return "int8_unrot"
    # All remaining 2D linear projections with K % 128 == 0 use HINT8_G128
    if shape[1] % 128 == 0:
        return "hint8"
    return "native"


def parse_safetensors_mmap(path: Path) -> Tuple[Any, mmap.mmap, Dict[str, Any], int]:
    fh = open(path, "rb")
    mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    hlen = struct.unpack_from("<Q", mm, 0)[0]
    hdr = json.loads(mm[8 : 8 + hlen].decode("utf-8"))
    return fh, mm, hdr, 8 + hlen


def parse_moe_key(name: str) -> Tuple[int, int, str]:
    # model.language_model.layers.{L}.mlp.experts.{E}.{proj}.weight
    parts = name.split(".")
    layer = int(parts[3])
    expert = int(parts[6])
    proj = parts[7]
    return layer, expert, proj


def run_streaming_pack(args: argparse.Namespace) -> int:
    from huggingface_hub import HfApi, hf_hub_download, hf_hub_url, get_token
    import urllib.request

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    scratch_dir = Path(args.scratch_dir).resolve() if args.scratch_dir else (out_dir / ".tmp_shards")
    scratch_dir.mkdir(parents=True, exist_ok=True)

    # 1. Fetch metadata/config/tokenizer files & index
    print(f"[pack] Fetching metadata & index from {args.repo} ...", flush=True)
    api = HfApi()
    repo_files = {s.rfilename for s in api.model_info(args.repo, files_metadata=False).siblings}
    for fname in _COPY_FILES:
        if fname in repo_files:
            src = Path(hf_hub_download(args.repo, fname))
            dst_meta = out_dir / fname
            if dst_meta.exists():
                dst_meta.unlink()
            shutil.copyfile(src, dst_meta)

    idx_path = Path(hf_hub_download(args.repo, "model.safetensors.index.json"))
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    wm: Dict[str, str] = idx["weight_map"]
    all_shards = sorted(set(wm.values()))
    if args.max_shards > 0:
        all_shards = all_shards[: args.max_shards]

    # Count expected experts per (layer, proj) across selected shards
    expected_experts: Dict[Tuple[int, str], int] = defaultdict(int)
    selected_set = set(all_shards)
    for k, sh in wm.items():
        if sh in selected_set and ".mlp.experts." in k and k.endswith(".weight"):
            L, E, proj = parse_moe_key(k)
            expected_experts[(L, proj)] += 1

    print(
        f"[pack] Streaming {len(all_shards)} shards -> {out_dir} "
        f"(MLX={'ON' if (mx is not None and not args.cpu) else 'OFF'}, "
        f"prefetch={args.prefetch}, workers={args.download_workers})",
        flush=True,
    )

    quantizer = HintQuantizer(use_mlx=not args.cpu)
    writer = SioqMultiShardWriter(
        out_dir,
        max_shard_bytes=int(args.max_shard_gib * (1 << 30)),
        version_major=9 if args.v09 else 8,
    )

    # Parallel streaming downloader writing shards directly to scratch_dir in order
    tok = get_token()
    ready_q: "queue.Queue[Tuple[int, str, Path] | Exception | None]" = queue.Queue(maxsize=args.prefetch)
    stop_ev = threading.Event()

    def download_one(sh_name: str) -> Path:
        dst = scratch_dir / sh_name
        part = scratch_dir / (sh_name + ".part")
        if dst.is_file() and dst.stat().st_size > 1024:
            return dst
        url = hf_hub_url(args.repo, sh_name)
        for attempt in range(5):
            try:
                req = urllib.request.Request(url)
                if tok:
                    req.add_header("Authorization", f"Bearer {tok}")
                with urllib.request.urlopen(req, timeout=180) as resp, open(part, "wb") as out_f:
                    while True:
                        chunk = resp.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        out_f.write(chunk)
                part.replace(dst)
                return dst
            except Exception as e:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        return dst

    def producer() -> None:
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.download_workers) as pool:
                futs: Dict[int, concurrent.futures.Future] = {}
                next_submit = 0
                next_emit = 0
                window = max(args.prefetch, args.download_workers)
                while next_emit < len(all_shards) and not stop_ev.is_set():
                    while next_submit < len(all_shards) and (next_submit - next_emit) < window:
                        futs[next_submit] = pool.submit(download_one, all_shards[next_submit])
                        next_submit += 1
                    fut = futs.pop(next_emit)
                    p = fut.result()
                    ready_q.put((next_emit, all_shards[next_emit], p))
                    next_emit += 1
            ready_q.put(None)
        except Exception as exc:
            ready_q.put(exc)

    dl_thread = threading.Thread(target=producer, daemon=True)
    dl_thread.start()

    # In-flight stacked MoE buffers: (L, proj) -> {"rows": N, "cols": K, "n_exp": int, "data": {e: bytes}, "scales": {e: bytes}, "aux": {e: bytes}}
    moe_bufs: Dict[Tuple[int, str], Dict[str, Any]] = {}
    t_start = time.time()
    bytes_in = 0
    stacked_flushed = 0

    try:
        while True:
            item = ready_q.get()
            if item is None:
                break
            if isinstance(item, Exception):
                raise item
            si, sh_name, sh_path = item
            sh_size = sh_path.stat().st_size
            bytes_in += sh_size

            fh, mm, hdr, data_base = parse_safetensors_mmap(sh_path)
            mv = memoryview(mm)
            try:
                for tname, meta in hdr.items():
                    if tname == "__metadata__":
                        continue
                    dtype = meta["dtype"]
                    shape = meta["shape"]
                    off0, off1 = meta["data_offsets"]
                    raw = mv[data_base + off0 : data_base + off1]
                    try:
                        params = 1
                        for dim in shape:
                            params *= dim

                        kind = classify_tensor(tname, shape)
                        if kind == "moe_expert":
                            L, E, proj = parse_moe_key(tname)
                            R, K = shape[0], shape[1]
                            if args.v09:
                                c_b, s_b, a_b = quantizer.quant_hi4_row_u4(raw, dtype, R, K, mse_clip=True)
                            else:
                                c_b, s_b, a_b = quantizer.quant_hint4(raw, dtype, R, K)
                            key = (L, proj)
                            st = moe_bufs.get(key)
                            if st is None:
                                st = {
                                    "rows": R,
                                    "cols": K,
                                    "dtype": dtype,
                                    "data": {},
                                    "scales": {},
                                    "aux": {},
                                }
                                moe_bufs[key] = st
                            st["data"][E] = c_b
                            st["scales"][E] = s_b
                            st["aux"][E] = a_b
                            if len(st["data"]) == expected_experts[key]:
                                exp_ids = sorted(st["data"].keys())
                                n_exp = len(exp_ids)
                                stacked_data = b"".join(st["data"][e] for e in exp_ids)
                                stacked_sup = b"".join(st["scales"][e] for e in exp_ids)
                                stacked_sub = b"".join(st["aux"][e] for e in exp_ids)
                                del moe_bufs[key]
                                if args.v09:
                                    # v0.9.0 packs [hi_super_f16 | hi4_sub_u4] contiguously inside scales (aux_bytes == 0)
                                    writer.add_tensor(
                                        name=f"model.language_model.layers.{L}.mlp.experts.{proj}",
                                        tier=SIOQ_TIER_HINT4_G16,
                                        act_mode=SIOQ_ACT_INT8_ROT,
                                        rotation=SIOQ_ROT_FWHT128_2D_SIGNS,
                                        scale_mode=SIOQ_SCALE_HI4_ROW_U4,
                                        rate_q4=17,
                                        rows=n_exp * R,
                                        cols=K,
                                        num_experts=n_exp,
                                        rot_seed_right=SIOQ_HINT_SEED_RIGHT,
                                        data=stacked_data,
                                        scales=stacked_sup + stacked_sub,
                                        aux=b"",
                                        orig_dtype=dtype,
                                        orig_shape=[n_exp, R, K],
                                        params=n_exp * R * K,
                                    )
                                else:
                                    writer.add_tensor(
                                        name=f"model.language_model.layers.{L}.mlp.experts.{proj}",
                                        tier=SIOQ_TIER_HINT4_G16,
                                        act_mode=SIOQ_ACT_INT8_ROT,
                                        rotation=SIOQ_ROT_FWHT128_2D_SIGNS,
                                        scale_mode=SIOQ_SCALE_G128_U4_SUB16,
                                        rate_q4=16,
                                        rows=n_exp * R,
                                        cols=K,
                                        num_experts=n_exp,
                                        rot_seed_right=SIOQ_HINT_SEED_RIGHT,
                                        data=stacked_data,
                                        scales=stacked_sup,
                                        aux=stacked_sub,
                                        orig_dtype=dtype,
                                        orig_shape=[n_exp, R, K],
                                        params=n_exp * R * K,
                                    )
                                del stacked_data, stacked_sup, stacked_sub
                                stacked_flushed += 1
                        elif kind == "hint8":
                            R, K = shape[0], shape[1]
                            if args.v09:
                                # Selective ROT_HWIDE on o_proj and dense (non-shared) mlp.down_proj;
                                # keep shared_experts.down_proj & lm_head on ROT_H128 for fused dual FWHT & draft_head_q4.
                                use_wide = (
                                    tname.endswith(".self_attn.o_proj.weight")
                                    or (tname.endswith(".mlp.down_proj.weight") and ".shared_experts." not in tname)
                                )
                                d_b, s_b, rot_mode = quantizer.quant_hi8_row(raw, dtype, R, K, wide=use_wide)
                                writer.add_tensor(
                                    name=tname,
                                    tier=SIOQ_TIER_A8_PREFILL,
                                    act_mode=SIOQ_ACT_INT8_ROT,
                                    rotation=rot_mode,
                                    scale_mode=SIOQ_SCALE_HI_ROW_F16,
                                    rate_q4=32,
                                    rows=R,
                                    cols=K,
                                    num_experts=1,
                                    rot_seed_right=SIOQ_HINT_SEED_RIGHT,
                                    data=d_b,
                                    scales=s_b,
                                    orig_dtype=dtype,
                                    orig_shape=shape,
                                    params=params,
                                )
                            else:
                                d_b, s_b = quantizer.quant_hint8(raw, dtype, R, K, rotate=True)
                                writer.add_tensor(
                                    name=tname,
                                    tier=SIOQ_TIER_A8_PREFILL,
                                    act_mode=SIOQ_ACT_INT8_ROT,
                                    rotation=SIOQ_ROT_FWHT128_2D_SIGNS,
                                    scale_mode=SIOQ_SCALE_G128_FP16_HINT,
                                    rate_q4=32,
                                    rows=R,
                                    cols=K,
                                    num_experts=1,
                                    rot_seed_right=SIOQ_HINT_SEED_RIGHT,
                                    data=d_b,
                                    scales=s_b,
                                    orig_dtype=dtype,
                                    orig_shape=shape,
                                    params=params,
                                )
                        elif kind == "int8_unrot":
                            R, K = shape[0], shape[1]
                            d_b, s_b = quantizer.quant_hint8(raw, dtype, R, K, rotate=False)
                            writer.add_tensor(
                                name=tname,
                                tier=SIOQ_TIER_A8_PREFILL,
                                act_mode=SIOQ_ACT_BF16,
                                rotation=SIOQ_ROT_NONE,
                                scale_mode=SIOQ_SCALE_G128_FP16_HINT,
                                rate_q4=32,
                                rows=R,
                                cols=K,
                                num_experts=1,
                                rot_seed_right=0,
                                data=d_b,
                                scales=s_b,
                                orig_dtype=dtype,
                                orig_shape=shape,
                                params=params,
                            )
                        else:
                            tier = SIOQ_TIER_NATIVE_FP32 if dtype == "F32" else (SIOQ_TIER_NATIVE_FP16 if dtype == "F16" else SIOQ_TIER_NATIVE_BF16)
                            if len(shape) == 0:
                                r_d, c_d = 1, 1
                            elif len(shape) == 1:
                                r_d, c_d = shape[0], 1
                            else:
                                r_d = 1
                                for dim in shape[:-1]:
                                    r_d *= dim
                                c_d = shape[-1]
                            writer.add_tensor(
                                name=tname,
                                tier=tier,
                                act_mode=SIOQ_ACT_BF16,
                                rotation=SIOQ_ROT_NONE,
                                scale_mode=SIOQ_SCALE_NONE,
                                rate_q4=64 if dtype == "BF16" else 128,
                                rows=r_d,
                                cols=c_d,
                                num_experts=1,
                                rot_seed_right=0,
                                data=raw,
                                orig_dtype=dtype,
                                orig_shape=shape,
                                params=params,
                            )
                    finally:
                        raw.release()
            finally:
                mv.release()
                mm.close()
                fh.close()
                if mx is not None and not args.cpu:
                    mx.clear_cache()

            if not args.keep_bf16:
                try:
                    sh_path.unlink()
                except OSError:
                    pass

            dt = time.time() - t_start
            mib_s = (bytes_in / (1024 * 1024)) / max(dt, 1e-6)
            eta_m = ((len(all_shards) - si - 1) * (dt / (si + 1))) / 60.0
            print(
                f"[pack] shard {si + 1:3d}/{len(all_shards)} ({sh_name}) done | "
                f"{bytes_in / (1024**3):6.2f} GiB in ({mib_s:5.1f} MiB/s) | "
                f"sioq_shards={len(writer.shard_files)} moe_flushed={stacked_flushed} inflight_moe={len(moe_bufs)} | "
                f"ETA {eta_m:.1f} min",
                flush=True,
            )
    finally:
        stop_ev.set()

    if moe_bufs:
        raise RuntimeError(f"Unflushed MoE buffers remain: {list(moe_bufs.keys())}")

    summary = writer.finalize()
    if not args.keep_bf16:
        try:
            shutil.rmtree(scratch_dir, ignore_errors=True)
        except OSError:
            pass

    print("\n[pack] Finalized SIOQ0001 container:", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

    if args.verify:
        t0 = time.time()
        scnt, tcnt, wsha = verify_sioq_dir(out_dir)
        print(
            f"[verify] PASS: {scnt} shards, {tcnt} tensors, 16 KiB aligned, "
            f"all CRC32C valid, weights_sha256={wsha} ({time.time() - t0:.2f}s)",
            flush=True,
        )
    return 0


def run_self_test() -> int:
    print("[self-test] Testing HINT4_U4_LINEAR & HINT8_G128 roundtrip + SIOQ0001 CRC32C...", flush=True)
    rng = np.random.default_rng(42)
    R, K = 64, 512
    w_f32 = (rng.standard_normal((R, K)).astype(np.float32) * 0.04)
    w_f32[:, ::64] *= 8.0  # heavy-tailed outlier channels
    q = HintQuantizer(use_mlx=(mx is not None))
    raw = memoryview(w_f32.tobytes())

    # 1. HINT4 roundtrip
    c4, s4, a4 = q.quant_hint4(raw, "F32", R, K)
    assert len(c4) == R * (K // 2)
    assert len(s4) == R * (K // 128) * 2
    assert len(a4) == R * (K // 32)
    codes = np.frombuffer(c4, dtype=np.uint8).reshape(R, K // 2)
    q_lo = (codes & 0x0F).astype(np.int32) - 8
    q_hi = (codes >> 4).astype(np.int32) - 8
    q_full = np.stack([q_lo, q_hi], axis=-1).reshape(R, K // 16, 16)
    subs = np.frombuffer(a4, dtype=np.uint8).reshape(R, K // 32)
    m_lo = (subs & 0x0F).astype(np.int32) + 1
    m_hi = (subs >> 4).astype(np.int32) + 1
    m_full = np.stack([m_lo, m_hi], axis=-1).reshape(R, K // 16, 1)
    w_i8 = (q_full * m_full).reshape(R, K // 128, 128)
    assert int(w_i8.min()) >= -112 and int(w_i8.max()) <= 112
    sup = np.frombuffer(s4, dtype=np.float16).astype(np.float32).reshape(R, K // 128, 1)
    w_rec4 = ((w_i8.astype(np.float32) * sup) @ q.h128_np).reshape(R, K) * q.signs_np[:K]
    sqnr4 = 10.0 * math.log10(float(np.sum(w_f32 ** 2)) / float(np.sum((w_f32 - w_rec4) ** 2) + 1e-30))
    assert sqnr4 > 19.5, f"HINT4 SQNR too low: {sqnr4:.2f} dB"

    # 2. HINT8 roundtrip
    d8, s8 = q.quant_hint8(raw, "F32", R, K, rotate=True)
    w8 = np.frombuffer(d8, dtype=np.int8).astype(np.float32).reshape(R, K // 128, 128)
    sc8 = np.frombuffer(s8, dtype=np.float16).astype(np.float32).reshape(R, K // 128, 1)
    w_rec8 = ((w8 * sc8) @ q.h128_np).reshape(R, K) * q.signs_np[:K]
    sqnr8 = 10.0 * math.log10(float(np.sum(w_f32 ** 2)) / float(np.sum((w_f32 - w_rec8) ** 2) + 1e-30))
    assert sqnr8 > 42.0, f"HINT8 SQNR too low: {sqnr8:.2f} dB"

    # 3. SIOQ0001 write + verify
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        w = SioqMultiShardWriter(td_p, max_shard_bytes=1 << 20)
        w.add_tensor(
            name="test.moe.gate_proj",
            tier=SIOQ_TIER_HINT4_G16,
            act_mode=SIOQ_ACT_INT8_ROT,
            rotation=SIOQ_ROT_FWHT128_2D_SIGNS,
            scale_mode=SIOQ_SCALE_G128_U4_SUB16,
            rate_q4=16,
            rows=R,
            cols=K,
            num_experts=1,
            rot_seed_right=SIOQ_HINT_SEED_RIGHT,
            data=c4,
            scales=s4,
            aux=a4,
            params=R * K,
        )
        w.add_tensor(
            name="test.dense.weight",
            tier=SIOQ_TIER_A8_PREFILL,
            act_mode=SIOQ_ACT_INT8_ROT,
            rotation=SIOQ_ROT_FWHT128_2D_SIGNS,
            scale_mode=SIOQ_SCALE_G128_FP16_HINT,
            rate_q4=32,
            rows=R,
            cols=K,
            num_experts=1,
            rot_seed_right=SIOQ_HINT_SEED_RIGHT,
            data=d8,
            scales=s8,
            params=R * K,
        )
        summary = w.finalize()
        scnt, tcnt, wsha = verify_sioq_dir(td_p)
        assert scnt == 1 and tcnt == 2 and wsha == summary["weights_sha256"]

    print(
        f"[self-test] PASS: HINT4 SQNR={sqnr4:.2f} dB, HINT8 SQNR={sqnr8:.2f} dB, "
        f"SIOQ0001 verified (CRC32C OK, weights_sha256={wsha[:16]}...)",
        flush=True,
    )
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", default="zai-org/GLM-5.3-Flash-BF16", help="HF repo id")
    p.add_argument("--out-dir", type=str, default="", help="Output SIOQ0001 directory")
    p.add_argument("--scratch-dir", type=str, default="", help="Temporary shard download directory")
    p.add_argument("--max-shard-gib", type=float, default=15.0, help="Max GiB per .sioq shard (<= 16)")
    p.add_argument("--prefetch", type=int, default=4, help="Max shards prefetched ahead of quantizer")
    p.add_argument("--download-workers", type=int, default=4, help="Parallel HTTP download workers")
    p.add_argument("--max-shards", type=int, default=0, help="Limit shards for smoke tests (0=all)")
    p.add_argument("--keep-bf16", action="store_true", help="Do not delete downloaded BF16 shards")
    p.add_argument("--cpu", action="store_true", help="Force NumPy CPU quantizer instead of MLX GPU")
    p.add_argument("--v09", action="store_true", help="Pack SiOQ v0.9.0 zero-drain HI8_ROW + HI4_ROW_U4 (MSE-clipped, ROT_HWIDE)")
    p.add_argument("--verify", action="store_true", default=True, help="Verify all CRC32C after finalize")
    p.add_argument("--self-test", action="store_true", help="Run roundtrip and container self-test")
    args = p.parse_args()
    if args.self_test:
        return run_self_test()
    if not args.out_dir:
        p.error("--out-dir is required unless --self-test is set")
    return run_streaming_pack(args)


if __name__ == "__main__":
    sys.exit(main())
