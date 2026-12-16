#!/usr/bin/env python3
"""
SiOQ v0.9.5 Scale-Only Calibration Sidecar Healer (`sioq_heal_scales.py`).

Generates a cryptographically pinned `.sioq-scales` ("SIOQSC01") sidecar overlay
that optimizes ONLY per-tile/per-row FP16 scales of an immutable `.sioq` container
against reference FP32/BF16 weights and optional per-channel activation/Hessian
diagonal importance weights `h_diag[cols]` (`--mode mse`) or output-distribution
KL divergence over calibration hidden states (`--mode kl`, with strict rollback):

  s* = sum_i(h_i * w_ref_i * w_unit_i) / sum_i(h_i * w_unit_i^2)

Supported tiers:
  - `SIOQ_TIER_TRELLIS_I8` (`TILE128_FP16`, `TRELLIS_G128_F16`, `TRELLIS_ROW_U4_G128`)
  - `SIOQ_TIER_HSQ4` (`HSQ4_ROW_U2_G8`, `HSQ4_ROW_U4_G16` leading per-row FP16 super-scales)
  - `SIOQ_TIER_HI8` / `SIOQ_TIER_HI6` (`SIOQ_SCALE_HI_ROW_F16` per-row FP16 scales)
  - `SIOQ_TIER_HI4` (`SIOQ_SCALE_HI4_ROW_U4` leading per-row FP16 super-scales)
  - `SIOQ_TIER_NVFP4` (`G16_E4M3_TENSOR` damped Hessian SoScale)

Validates the emitted `.sioq-scales` sidecar fail-closed via `libsioq`'s
`sioq_scale_overlay_open()` + `sioq_scale_overlay_validate_against()`.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import sioq_convert as conv  # noqa: E402
import sioq_pack_model as pm  # noqa: E402

SIOQ_SCALE_DTYPE_RAW = 0
SIOQ_SCALE_DTYPE_FP16 = 1
SIOQ_SCALE_DTYPE_E4M3 = 4
SIOQ_SCALE_OVERLAY_FLAG_REQUIRE_BASE_CRC = 1 << 0


class SioqScaleOverlayPatch(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char_p),
        ("expected_tier", ctypes.c_uint32),
        ("expected_scale_mode", ctypes.c_uint32),
        ("scale_dtype", ctypes.c_uint32),
        ("expected_base_scale_crc32", ctypes.c_uint32),
        ("scales", ctypes.c_void_p),
        ("scale_bytes", ctypes.c_size_t),
    ]


def _bind_overlay_api(lib: ctypes.CDLL) -> None:
    lib.sioq_scale_overlay_write.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint32,
        ctypes.POINTER(SioqScaleOverlayPatch),
        ctypes.c_uint32,
    ]
    lib.sioq_scale_overlay_write.restype = ctypes.c_int

    lib.sioq_scale_overlay_open.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
    lib.sioq_scale_overlay_open.restype = ctypes.c_int

    lib.sioq_scale_overlay_validate_against.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.sioq_scale_overlay_validate_against.restype = ctypes.c_int

    lib.sioq_scale_overlay_close.argtypes = [ctypes.c_void_p]
    lib.sioq_scale_overlay_close.restype = None

    lib.sioq_reader_source_sha256.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8)]
    lib.sioq_reader_source_sha256.restype = ctypes.c_bool


def _f32_to_f16_u16(x: float) -> int:
    if not math.isfinite(x):
        return 0
    x = max(-65504.0, min(65504.0, float(x)))
    return struct.unpack("<H", struct.pack("<e", x))[0]


def _f16_u16_to_f32(u: int) -> float:
    return float(struct.unpack("<e", struct.pack("<H", u & 0xFFFF))[0])


def _heal_pop25_tile_scales(
    lib: ctypes.CDLL,
    desc: Any,
    data_ptr: int,
    base_scales_bytes: bytes,
    w_ref: Sequence[float],
    h_diag: Sequence[float],
) -> Tuple[bytes, float, float]:
    """Compute Hessian-weighted closed-form optimal per-128x128 FP16 scales for a POP25 tensor."""
    rows, cols = int(desc.rows), int(desc.cols)
    tr_cnt, tc_cnt = rows // 128, cols // 128
    n_tiles = tr_cnt * tc_cnt

    # Decode unit-scale POP25 matrix (scale=1.0 for every tile) via C reference decoder
    ones_f16 = (ctypes.c_uint16 * n_tiles)(*([0x3C00] * n_tiles))
    w_unit_buf = (ctypes.c_float * (rows * cols))()
    cfg = conv.SioqTrellisCfg(
        rate_q4=int(desc.rate_q4),
        state_bits=int(desc.state_bits),
        codebook=int(desc.codebook),
        open_chain=False,
        max_closures=3,
        scale_override=0.0,
    )
    if int(desc.rotation) == pm.SIOQ_ROT_NONE:
        dec_nr = lib.sioq_trellis_decode_matrix_norot
        dec_nr.argtypes = [
            ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(conv.SioqTrellisCfg), ctypes.POINTER(ctypes.c_float),
        ]
        dec_nr.restype = ctypes.c_int
        rc = dec_nr(
            ctypes.cast(data_ptr, ctypes.POINTER(ctypes.c_uint8)),
            ones_f16, rows, cols, ctypes.byref(cfg), w_unit_buf,
        )
    else:
        rc = lib.sioq_trellis_decode_matrix(
            ctypes.cast(data_ptr, ctypes.POINTER(ctypes.c_uint8)),
            ones_f16,
            None,
            rows,
            cols,
            ctypes.byref(cfg),
            int(desc.rot_seed_left),
            int(desc.rot_seed_right),
            w_unit_buf,
        )
    if rc != 0:
        raise RuntimeError(f"sioq_trellis_decode_matrix failed during scale healing: {rc}")
    w_unit = list(w_unit_buf)

    base_u16 = list(struct.unpack(f"<{n_tiles}H", base_scales_bytes))
    new_u16: List[int] = [0] * n_tiles
    sig_sum = 0.0
    err_before = 0.0
    err_after = 0.0

    for tr in range(tr_cnt):
        for tc in range(tc_cnt):
            tid = tr * tc_cnt + tc
            old_sc = _f16_u16_to_f32(base_u16[tid])
            num = 0.0
            den = 0.0
            for r_loc in range(128):
                base_idx = (tr * 128 + r_loc) * cols + tc * 128
                for c_loc in range(128):
                    idx = base_idx + c_loc
                    h = h_diag[tc * 128 + c_loc]
                    wr = w_ref[idx]
                    wu = w_unit[idx]
                    num += h * wr * wu
                    den += h * wu * wu
            opt_sc = (num / den) if den > 1e-24 else old_sc
            if opt_sc <= 0.0 or not math.isfinite(opt_sc):
                opt_sc = old_sc
            new_h = _f32_to_f16_u16(opt_sc)
            new_sc = _f16_u16_to_f32(new_h)
            new_u16[tid] = new_h

            for r_loc in range(128):
                base_idx = (tr * 128 + r_loc) * cols + tc * 128
                for c_loc in range(128):
                    idx = base_idx + c_loc
                    h = h_diag[tc * 128 + c_loc]
                    wr = w_ref[idx]
                    wu = w_unit[idx]
                    sig_sum += h * wr * wr
                    d0 = wr - old_sc * wu
                    d1 = wr - new_sc * wu
                    err_before += h * d0 * d0
                    err_after += h * d1 * d1

    snr_before = 10.0 * math.log10(sig_sum / max(err_before, 1e-30)) if sig_sum > 0 else 0.0
    snr_after = 10.0 * math.log10(sig_sum / max(err_after, 1e-30)) if sig_sum > 0 else 0.0
    return struct.pack(f"<{n_tiles}H", *new_u16), snr_before, snr_after


def _kl_guided_scale_refine_rows(
    w_ref: Sequence[float],
    w_unit: Sequence[float],
    init_scales_f16: Sequence[int],
    rows: int,
    cols: int,
    x_calib: Sequence[Sequence[float]],
    temperature: float = 1.0,
) -> Tuple[List[int], float, float]:
    """KL-guided per-row FP16 scale refinement with strict rollback if KL does not improve.

    Minimizes teacher-vs-student output distribution KL over calibration hidden states `x_calib`:
      KL(softmax(Y_ref / T) || softmax(Y_cand(s) / T))
    where Y_ref[b, r] = dot(W_ref[r], x_b) and Y_cand[b, r] = s[r] * dot(W_unit[r], x_b).
    Because Y_cand[b, r] is linear in s[r], each row's exact KL gradient and positive-definite
    Fisher curvature are closed-form across the calibration batch!
    """
    n_b = len(x_calib)
    if n_b == 0:
        return list(init_scales_f16), 0.0, 0.0

    # Precompute teacher outputs y_ref[b][r] and unit-scale student outputs y_unit[b][r]
    y_ref: List[List[float]] = []
    y_unit: List[List[float]] = []
    for xb in x_calib:
        yr_b: List[float] = []
        yu_b: List[float] = []
        for r in range(rows):
            base_r = r * cols
            dr = 0.0
            du = 0.0
            for c in range(cols):
                xv = float(xb[c])
                dr += w_ref[base_r + c] * xv
                du += w_unit[base_r + c] * xv
            yr_b.append(dr)
            yu_b.append(du)
        y_ref.append(yr_b)
        y_unit.append(yu_b)

    inv_t = 1.0 / max(1e-6, float(temperature))

    def eval_kl(sc_f32: Sequence[float]) -> float:
        kl_tot = 0.0
        for b in range(n_b):
            yr = y_ref[b]
            yu = y_unit[b]
            mr = max(v * inv_t for v in yr)
            er = [math.exp(v * inv_t - mr) for v in yr]
            zr = sum(er)
            pr = [e / zr for e in er]
            lpr = [math.log(max(p, 1e-30)) for p in pr]

            yc = [yu[r] * sc_f32[r] * inv_t for r in range(rows)]
            mc = max(yc)
            ec = [math.exp(v - mc) for v in yc]
            zc = sum(ec)
            lpc = [v - mc - math.log(zc) for v in yc]
            kl_tot += max(0.0, sum(pr[r] * (lpr[r] - lpc[r]) for r in range(rows)))
        return kl_tot / n_b

    s_cur = [_f16_u16_to_f32(u) for u in init_scales_f16]
    kl_before = eval_kl(s_cur)
    s_best = list(s_cur)
    kl_best = kl_before

    # Damped diagonal Fisher-Newton steps on per-row scale vector s[r]
    for _step in range(8):
        grad = [0.0] * rows
        hess = [1e-6] * rows
        for b in range(n_b):
            yr = y_ref[b]
            yu = y_unit[b]
            mr = max(v * inv_t for v in yr)
            er = [math.exp(v * inv_t - mr) for v in yr]
            zr = sum(er)
            pr = [e / zr for e in er]

            yc = [yu[r] * s_cur[r] * inv_t for r in range(rows)]
            mc = max(yc)
            ec = [math.exp(v - mc) for v in yc]
            zc = sum(ec)
            pc = [e / zc for e in ec]

            for r in range(rows):
                u = yu[r] * inv_t
                grad[r] += (pc[r] - pr[r]) * u
                hess[r] += pc[r] * (1.0 - pc[r]) * u * u

        # Backtracking line search with FP16 quantization in-the-loop
        improved = False
        for alpha in (0.5, 0.25, 0.10, 0.03):
            cand_u16 = [
                _f32_to_f16_u16(max(1e-6, s_cur[r] - alpha * (grad[r] / (hess[r] + 1e-4))))
                for r in range(rows)
            ]
            cand_f32 = [_f16_u16_to_f32(u) for u in cand_u16]
            kl_c = eval_kl(cand_f32)
            if kl_c < kl_best - 1e-12:
                s_cur = cand_f32
                s_best = cand_f32
                kl_best = kl_c
                improved = True
                break
        if not improved:
            break

    # Strict rollback if KL did not improve
    if kl_best >= kl_before:
        return list(init_scales_f16), kl_before, kl_before
    return [_f32_to_f16_u16(v) for v in s_best], kl_before, kl_best


def heal_sioq_scales(
    base_dir: Union[str, Path],
    ref_safetensors: Union[str, Path],
    out_overlay_path: Union[str, Path],
    h_diag_by_tensor: Optional[Dict[str, Sequence[float]]] = None,
    lib_path: Optional[Union[str, Path]] = None,
    quiet: bool = False,
    mode: str = "mse",
    calib_x_by_tensor: Optional[Dict[str, Sequence[Sequence[float]]]] = None,
) -> Dict[str, Any]:
    """Optimize FP16 scales for POP25 trellis tensors in `base_dir` and write a verified `.sioq-scales` sidecar."""
    lib = conv.load_libsioq(lib_path)
    _bind_overlay_api(lib)

    # Index reference tensors from safetensors
    ref_map: Dict[str, Tuple[str, List[int], bytes]] = {}
    for sf in pm._iter_safetensors_files(ref_safetensors):
        for name, dtype, shape, raw in pm._stream_safetensors_file(sf):
            ref_map[name] = (dtype, shape, raw)

    reader = ctypes.c_void_p()
    rc = lib.sioq_reader_open(str(base_dir).encode("utf-8"), ctypes.byref(reader))
    if rc != 0:
        raise RuntimeError(f"sioq_reader_open({base_dir}) failed: {rc}")

    try:
        wt_sha = (ctypes.c_uint8 * 32)()
        if not lib.sioq_reader_weights_sha256(reader, wt_sha):
            rc = lib.sioq_compute_weights_sha256(reader, wt_sha)
            if rc != 0:
                raise RuntimeError(f"sioq_compute_weights_sha256 failed: {rc}")
        src_sha = (ctypes.c_uint8 * 32)()
        lib.sioq_reader_source_sha256(reader, src_sha)

        n_tensors = int(lib.sioq_reader_tensor_count(reader))
        patches_py: List[Tuple[bytes, int, int, int, int, bytes]] = []
        reports: List[Dict[str, Any]] = []

        for idx in range(n_tensors):
            desc_p = lib.sioq_reader_tensor_at(reader, ctypes.c_uint32(idx))
            desc = desc_p.contents
            name = desc.name.decode("utf-8", errors="replace").rstrip("\x00")
            if int(desc.tier) == pm.SIOQ_TIER_TRELLIS_I8 and int(desc.scale_mode) in (
                pm.SIOQ_SCALE_TILE128_FP16,
                pm.SIOQ_SCALE_TRELLIS_G128_F16,
                pm.SIOQ_SCALE_TRELLIS_ROW_U4_G128,
            ):
                pass
            elif int(desc.tier) == pm.SIOQ_TIER_HSQ4 and int(desc.scale_mode) in (
                pm.SIOQ_SCALE_HSQ4_ROW_U2_G8, pm.SIOQ_SCALE_HSQ4_ROW_U4_G16
            ):
                pass
            elif int(desc.tier) in (pm.SIOQ_TIER_HI8, pm.SIOQ_TIER_HI6) and int(desc.scale_mode) in (
                pm.SIOQ_SCALE_HI_ROW_F16, pm.SIOQ_SCALE_HI_G128_F16
            ):
                pass
            elif int(desc.tier) == pm.SIOQ_TIER_HI4 and int(desc.scale_mode) == pm.SIOQ_SCALE_HI4_ROW_U4:
                pass
            elif int(desc.tier) == pm.SIOQ_TIER_NVFP4 and int(desc.scale_mode) == pm.SIOQ_SCALE_G16_E4M3_TENSOR:
                pass
            else:
                continue
            if name not in ref_map:
                continue

            d_ptr = ctypes.c_void_p()
            s_ptr = ctypes.c_void_p()
            a_ptr = ctypes.c_void_p()
            rc = lib.sioq_reader_tensor_views(reader, desc_p, ctypes.byref(d_ptr), ctypes.byref(s_ptr), ctypes.byref(a_ptr))
            if rc != 0:
                raise RuntimeError(f"sioq_reader_tensor_views({name}) failed: {rc}")

            dtype, _, raw = ref_map[name]
            w_ref = pm._raw_to_f32_list(dtype, raw)
            rows, cols = int(desc.rows), int(desc.cols)
            if h_diag_by_tensor and name in h_diag_by_tensor:
                h_diag = list(h_diag_by_tensor[name])
            else:
                h_diag = [1.0] * cols

            base_sc = ctypes.string_at(s_ptr.value, int(desc.scale_bytes))
            base_crc = int(lib.sioq_crc32c(s_ptr, ctypes.c_size_t(int(desc.scale_bytes)), ctypes.c_uint32(0)))
            kl_info: Dict[str, float] = {}
            if int(desc.tier) == pm.SIOQ_TIER_TRELLIS_I8:
                sm_i = int(desc.scale_mode)
                if sm_i == pm.SIOQ_SCALE_TILE128_FP16:
                    new_sc, snr0, snr1 = _heal_pop25_tile_scales(lib, desc, d_ptr.value, base_sc, w_ref, h_diag)
                    dtype_out = SIOQ_SCALE_DTYPE_FP16
                else:
                    # v0.9.5 per-K=128 trellis scale healing (G128_F16 or ROW_U4_G128)
                    cfg = conv.SioqTrellisCfg(
                        rate_q4=int(desc.rate_q4),
                        state_bits=int(desc.state_bits),
                        codebook=int(desc.codebook),
                        open_chain=False,
                        max_closures=3,
                        scale_override=0.0,
                    )
                    dec_g128 = lib.sioq_trellis_decode_matrix_g128
                    dec_g128.argtypes = [
                        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
                        ctypes.c_uint32, ctypes.c_uint32,
                        ctypes.POINTER(conv.SioqTrellisCfg), ctypes.c_int, ctypes.c_int,
                        ctypes.c_uint64, ctypes.c_uint64, ctypes.POINTER(ctypes.c_float),
                    ]
                    dec_g128.restype = ctypes.c_int
                    n_kb = cols // 128
                    w_unit_buf = (ctypes.c_float * (rows * cols))()
                    if sm_i == pm.SIOQ_SCALE_TRELLIS_G128_F16:
                        unit_sc = struct.pack(f"<{rows * n_kb}H", *([0x3C00] * (rows * n_kb)))
                        us_buf = ctypes.create_string_buffer(unit_sc, len(unit_sc))
                        rc_d = dec_g128(
                            ctypes.cast(d_ptr.value, ctypes.POINTER(ctypes.c_uint8)),
                            ctypes.cast(us_buf, ctypes.POINTER(ctypes.c_uint8)),
                            rows, cols, ctypes.byref(cfg), sm_i, int(desc.rotation),
                            int(desc.rot_seed_left), int(desc.rot_seed_right), w_unit_buf,
                        )
                        if rc_d != 0:
                            raise RuntimeError(f"sioq_trellis_decode_matrix_g128 failed: {rc_d}")
                        w_unit = list(w_unit_buf)
                        old_u16 = struct.unpack_from(f"<{rows * n_kb}H", base_sc, 0)
                        new_u16: List[int] = [0] * (rows * n_kb)
                        sig = err0 = err1 = 0.0
                        for r in range(rows):
                            for kb in range(n_kb):
                                sid = r * n_kb + kb
                                s0 = _f16_u16_to_f32(old_u16[sid])
                                num = den = 0.0
                                base_idx = r * cols + kb * 128
                                for j in range(128):
                                    hw = h_diag[kb * 128 + j]
                                    wr = w_ref[base_idx + j]
                                    wu = w_unit[base_idx + j]
                                    num += hw * wr * wu
                                    den += hw * wu * wu
                                    sig += hw * wr * wr
                                    err0 += hw * (wr - s0 * wu) ** 2
                                s1_h = _f32_to_f16_u16(num / den) if (den > 1e-24 and num > 0.0) else old_u16[sid]
                                s1 = _f16_u16_to_f32(s1_h)
                                new_u16[sid] = s1_h
                                for j in range(128):
                                    hw = h_diag[kb * 128 + j]
                                    err1 += hw * (w_ref[base_idx + j] - s1 * w_unit[base_idx + j]) ** 2
                        new_sc = struct.pack(f"<{rows * n_kb}H", *new_u16)
                        snr0 = 10.0 * math.log10(sig / max(err0, 1e-30))
                        snr1 = 10.0 * math.log10(sig / max(err1, 1e-30))
                        dtype_out = SIOQ_SCALE_DTYPE_FP16
                    else:
                        # SIOQ_SCALE_TRELLIS_ROW_U4_G128: heal leading per-row FP16 super-scales
                        ones_sup = struct.pack(f"<{rows}H", *([0x3C00] * rows))
                        unit_sc = ones_sup + base_sc[rows * 2 :]
                        us_buf = ctypes.create_string_buffer(unit_sc, len(unit_sc))
                        rc_d = dec_g128(
                            ctypes.cast(d_ptr.value, ctypes.POINTER(ctypes.c_uint8)),
                            ctypes.cast(us_buf, ctypes.POINTER(ctypes.c_uint8)),
                            rows, cols, ctypes.byref(cfg), sm_i, int(desc.rotation),
                            int(desc.rot_seed_left), int(desc.rot_seed_right), w_unit_buf,
                        )
                        if rc_d != 0:
                            raise RuntimeError(f"sioq_trellis_decode_matrix_g128(ROW_U4) failed: {rc_d}")
                        w_unit = list(w_unit_buf)
                        old_f16 = struct.unpack_from(f"<{rows}H", base_sc, 0)
                        new_f16 = []
                        sig = err0 = err1 = 0.0
                        for r in range(rows):
                            s0 = _f16_u16_to_f32(old_f16[r])
                            num = den = 0.0
                            base_r = r * cols
                            for c in range(cols):
                                hw = h_diag[c]
                                wr = w_ref[base_r + c]
                                wu = w_unit[base_r + c]
                                num += hw * wr * wu
                                den += hw * wu * wu
                                sig += hw * wr * wr
                                err0 += hw * (wr - wu * s0) ** 2
                            s1_u16 = _f32_to_f16_u16(num / den) if (den > 1e-20 and num > 0.0) else old_f16[r]
                            s1 = _f16_u16_to_f32(s1_u16)
                            new_f16.append(s1_u16)
                            for c in range(cols):
                                err1 += h_diag[c] * (w_ref[base_r + c] - w_unit[base_r + c] * s1) ** 2
                        new_f16_final = new_f16
                        if mode == "kl" and calib_x_by_tensor and name in calib_x_by_tensor:
                            new_f16_final, kl0, kl1 = _kl_guided_scale_refine_rows(
                                w_ref, w_unit, new_f16, rows, cols, calib_x_by_tensor[name]
                            )
                            kl_info = {"kl_before": round(kl0, 6), "kl_after": round(kl1, 6)}
                        new_sc = struct.pack(f"<{rows}H", *new_f16_final) + base_sc[rows * 2 :]
                        snr0 = 10.0 * math.log10(sig / max(err0, 1e-30))
                        snr1 = 10.0 * math.log10(sig / max(err1, 1e-30))
                        dtype_out = SIOQ_SCALE_DTYPE_RAW
            elif int(desc.tier) in (pm.SIOQ_TIER_HI8, pm.SIOQ_TIER_HI6, pm.SIOQ_TIER_HI4):
                # Heal FP16 super-scales of HI8 / HI6 (ROW or G128) / HI4_ROW_U4
                is_g128 = (int(desc.scale_mode) == pm.SIOQ_SCALE_HI_G128_F16)
                nb_g128 = cols // 128
                n_sup = (rows * nb_g128) if is_g128 else rows
                ones_sup = struct.pack(f"<{n_sup}H", *([0x3C00] * n_sup))
                w_unit_buf = (ctypes.c_float * (rows * cols))()
                if int(desc.tier) == pm.SIOQ_TIER_HI8:
                    dec_fn = lib.sioq_hi8_decode
                    dec_fn.argtypes = [
                        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_uint16),
                        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int, ctypes.c_int,
                        ctypes.c_uint64, ctypes.POINTER(ctypes.c_float),
                    ]
                    dec_fn.restype = ctypes.c_int
                    ones_arr = (ctypes.c_uint16 * n_sup)(*([0x3C00] * n_sup))
                    rc_d = dec_fn(
                        ctypes.cast(d_ptr.value, ctypes.POINTER(ctypes.c_int8)), ones_arr,
                        rows, cols, int(desc.scale_mode), int(desc.rotation), int(desc.rot_seed_right), w_unit_buf,
                    )
                    tail_sc = b""
                    dtype_out = SIOQ_SCALE_DTYPE_FP16
                elif int(desc.tier) == pm.SIOQ_TIER_HI6:
                    dec_fn = lib.sioq_hi6_decode
                    dec_fn.argtypes = [
                        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint16),
                        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int, ctypes.c_int,
                        ctypes.c_uint64, ctypes.POINTER(ctypes.c_float),
                    ]
                    dec_fn.restype = ctypes.c_int
                    ones_arr = (ctypes.c_uint16 * n_sup)(*([0x3C00] * n_sup))
                    rc_d = dec_fn(
                        ctypes.cast(d_ptr.value, ctypes.POINTER(ctypes.c_uint8)), ones_arr,
                        rows, cols, int(desc.scale_mode), int(desc.rotation), int(desc.rot_seed_right), w_unit_buf,
                    )
                    tail_sc = b""
                    dtype_out = SIOQ_SCALE_DTYPE_FP16
                else:
                    dec_fn = lib.sioq_hi4_decode_packed
                    dec_fn.argtypes = [
                        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
                        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int, ctypes.c_int,
                        ctypes.c_uint64, ctypes.POINTER(ctypes.c_float),
                    ]
                    dec_fn.restype = ctypes.c_int
                    unit_scales = ones_sup + base_sc[rows * 2 :]
                    us_buf = ctypes.create_string_buffer(unit_scales, len(unit_scales))
                    rc_d = dec_fn(
                        ctypes.cast(d_ptr.value, ctypes.POINTER(ctypes.c_uint8)),
                        ctypes.cast(us_buf, ctypes.POINTER(ctypes.c_uint8)),
                        rows, cols, int(desc.scale_mode), int(desc.rotation), int(desc.rot_seed_right), w_unit_buf,
                    )
                    tail_sc = base_sc[rows * 2 :]
                    dtype_out = SIOQ_SCALE_DTYPE_RAW
                if rc_d != 0:
                    raise RuntimeError(f"HI decode failed during scale healing: {rc_d}")
                w_unit = list(w_unit_buf)
                old_f16 = struct.unpack_from(f"<{n_sup}H", base_sc, 0)
                new_f16 = []
                sig = err0 = err1 = 0.0
                if is_g128:
                    for r in range(rows):
                        base_r = r * cols
                        for b in range(nb_g128):
                            s_idx = r * nb_g128 + b
                            s0 = _f16_u16_to_f32(old_f16[s_idx])
                            num = den = 0.0
                            k0 = b * 128
                            for j in range(128):
                                c = k0 + j
                                hw = h_diag[c]
                                wr = w_ref[base_r + c]
                                wu = w_unit[base_r + c]
                                num += hw * wr * wu
                                den += hw * wu * wu
                                sig += hw * wr * wr
                                err0 += hw * (wr - wu * s0) ** 2
                            s1_u16 = _f32_to_f16_u16(num / den) if (den > 1e-20 and num > 0.0) else old_f16[s_idx]
                            s1 = _f16_u16_to_f32(s1_u16)
                            new_f16.append(s1_u16)
                            for j in range(128):
                                c = k0 + j
                                err1 += h_diag[c] * (w_ref[base_r + c] - w_unit[base_r + c] * s1) ** 2
                    new_sc = struct.pack(f"<{n_sup}H", *new_f16)
                    if mode == "kl" and calib_x_by_tensor and name in calib_x_by_tensor:
                        cx = calib_x_by_tensor[name]
                        def _eval_g128_kl(f16_list: Sequence[int]) -> float:
                            kl_tot = 0.0
                            for x_vec in cx:
                                yr = [sum(w_ref[rr * cols + cc] * x_vec[cc] for cc in range(cols)) for rr in range(rows)]
                                yc = []
                                for rr in range(rows):
                                    br = rr * cols
                                    acc = 0.0
                                    for bb in range(nb_g128):
                                        sv = _f16_u16_to_f32(f16_list[rr * nb_g128 + bb])
                                        kk0 = bb * 128
                                        acc += sv * sum(w_unit[br + kk0 + jj] * x_vec[kk0 + jj] for jj in range(128))
                                    yc.append(acc)
                                mr = max(yr)
                                er = [math.exp(v - mr) for v in yr]
                                zr = sum(er)
                                pr = [e / zr for e in er]
                                lpr = [math.log(max(p, 1e-30)) for p in pr]
                                mc = max(yc)
                                zc = sum(math.exp(v - mc) for v in yc)
                                lpc = [v - mc - math.log(zc) for v in yc]
                                kl_tot += max(0.0, sum(pr[rr] * (lpr[rr] - lpc[rr]) for rr in range(rows)))
                            return kl_tot / max(1, len(cx))
                        kl0 = _eval_g128_kl(old_f16)
                        kl1 = _eval_g128_kl(new_f16)
                        if kl1 > kl0 + 1e-12:
                            new_sc = struct.pack(f"<{n_sup}H", *old_f16)
                            kl1 = kl0
                        kl_info = {"kl_before": round(kl0, 6), "kl_after": round(kl1, 6)}
                else:
                    for r in range(rows):
                        s0 = _f16_u16_to_f32(old_f16[r])
                        num = den = 0.0
                        base_r = r * cols
                        for c in range(cols):
                            hw = h_diag[c]
                            wr = w_ref[base_r + c]
                            wu = w_unit[base_r + c]
                            num += hw * wr * wu
                            den += hw * wu * wu
                            sig += hw * wr * wr
                            err0 += hw * (wr - wu * s0) ** 2
                        s1_u16 = _f32_to_f16_u16(num / den) if (den > 1e-20 and num > 0.0) else old_f16[r]
                        s1 = _f16_u16_to_f32(s1_u16)
                        new_f16.append(s1_u16)
                        for c in range(cols):
                            err1 += h_diag[c] * (w_ref[base_r + c] - w_unit[base_r + c] * s1) ** 2
                    new_f16_final = new_f16
                    if mode == "kl" and calib_x_by_tensor and name in calib_x_by_tensor:
                        new_f16_final, kl0, kl1 = _kl_guided_scale_refine_rows(
                            w_ref, w_unit, new_f16, rows, cols, calib_x_by_tensor[name]
                        )
                        kl_info = {"kl_before": round(kl0, 6), "kl_after": round(kl1, 6)}
                    new_sc = struct.pack(f"<{rows}H", *new_f16_final) + tail_sc
                snr0 = 10.0 * math.log10(sig / max(err0, 1e-30))
                snr1 = 10.0 * math.log10(sig / max(err1, 1e-30))
            elif int(desc.tier) == pm.SIOQ_TIER_HSQ4:
                # Heal leading per-row FP16 super-scales of HSQ4 while preserving packed sub-scales
                sub_len = rows * (cols // 32)
                ones_sup = struct.pack(f"<{rows}H", *([0x3C00] * rows))
                unit_scales = ones_sup + base_sc[rows * 2 : rows * 2 + sub_len]
                w_unit_buf = (ctypes.c_float * (rows * cols))()
                dec_fn = lib.sioq_hsq4_decode_packed
                dec_fn.argtypes = [
                    ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
                    ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int, ctypes.c_int,
                    ctypes.c_uint64, ctypes.POINTER(ctypes.c_float),
                ]
                dec_fn.restype = ctypes.c_int
                us_buf = ctypes.create_string_buffer(unit_scales, len(unit_scales))
                rc_d = dec_fn(
                    ctypes.cast(d_ptr.value, ctypes.POINTER(ctypes.c_uint8)),
                    ctypes.cast(us_buf, ctypes.POINTER(ctypes.c_uint8)),
                    rows, cols, int(desc.scale_mode), int(desc.rotation), int(desc.rot_seed_right),
                    w_unit_buf,
                )
                if rc_d != 0:
                    raise RuntimeError(f"sioq_hsq4_decode_packed failed: {rc_d}")
                w_unit = list(w_unit_buf)
                old_f16 = struct.unpack_from(f"<{rows}H", base_sc, 0)
                new_f16: List[int] = []
                sig = err0 = err1 = 0.0
                for r in range(rows):
                    s0 = _f16_u16_to_f32(old_f16[r])
                    num = den = 0.0
                    base_r = r * cols
                    for c in range(cols):
                        hw = h_diag[c]
                        wr = w_ref[base_r + c]
                        wu = w_unit[base_r + c]
                        num += hw * wr * wu
                        den += hw * wu * wu
                        sig += hw * wr * wr
                        err0 += hw * (wr - wu * s0) ** 2
                    s1_u16 = _f32_to_f16_u16(num / den) if (den > 1e-20 and num > 0.0) else old_f16[r]
                    s1 = _f16_u16_to_f32(s1_u16)
                    new_f16.append(s1_u16)
                    for c in range(cols):
                        hw = h_diag[c]
                        wr = w_ref[base_r + c]
                        err1 += hw * (wr - w_unit[base_r + c] * s1) ** 2
                new_f16_final = new_f16
                if mode == "kl" and calib_x_by_tensor and name in calib_x_by_tensor:
                    new_f16_final, kl0, kl1 = _kl_guided_scale_refine_rows(
                        w_ref, w_unit, new_f16, rows, cols, calib_x_by_tensor[name]
                    )
                    kl_info = {"kl_before": round(kl0, 6), "kl_after": round(kl1, 6)}
                new_sc = struct.pack(f"<{rows}H", *new_f16_final) + base_sc[rows * 2 :]
                snr0 = 10.0 * math.log10(sig / max(err0, 1e-30))
                snr1 = 10.0 * math.log10(sig / max(err1, 1e-30))
                dtype_out = SIOQ_SCALE_DTYPE_RAW
            else:
                # NVFP4: heal per-16 E4M3FN scales with damped Hessian SoScale holding E2M1 nibbles fixed.
                # Supports both v0.9.6 (4B f32 tensor_scale prepended to scales, aux_bytes=0) and legacy (4B aux).
                n_blk = cols // 16
                nv_hdr_in_scales = (int(desc.aux_bytes) < 4 and len(base_sc) == rows * n_blk + 4)
                if nv_hdr_in_scales:
                    t_scale = struct.unpack("<f", base_sc[:4])[0]
                    sc_in = base_sc[4:]
                else:
                    aux_b = ctypes.string_at(a_ptr.value, int(desc.aux_bytes)) if int(desc.aux_bytes) >= 4 else struct.pack("<f", 1.0)
                    t_scale = struct.unpack("<f", aux_b[:4])[0]
                    sc_in = base_sc
                code_b = ctypes.string_at(d_ptr.value, int(desc.data_bytes))
                h_mean = sum(h_diag) / max(len(h_diag), 1)
                h_damp = [0.70 * float(h) + 0.30 * h_mean for h in h_diag]
                new_e4 = bytearray(len(sc_in))
                sig = err0 = err1 = 0.0
                for r in range(rows):
                    for b in range(n_blk):
                        old_c = sc_in[r * n_blk + b]
                        s0 = pm._E4M3_TABLE[old_c] * t_scale
                        c_off = r * (cols // 2) + b * 8
                        o_off = r * cols + b * 16
                        u16 = [0.0] * 16
                        for i in range(8):
                            by = code_b[c_off + i]
                            u16[2 * i] = pm._E2M1_TABLE[by & 0x0F]
                            u16[2 * i + 1] = pm._E2M1_TABLE[by >> 4]
                        num = den = 0.0
                        for i in range(16):
                            hw = h_damp[b * 16 + i]
                            wr = w_ref[o_off + i]
                            num += hw * wr * u16[i]
                            den += hw * u16[i] * u16[i]
                            sig += hw * wr * wr
                            err0 += hw * (wr - u16[i] * s0) ** 2
                        if den > 1e-20 and num > 0.0 and t_scale > 0.0:
                            s_opt = (num / den) / t_scale
                            best_c = pm._quant_e4m3fn_byte(s_opt) & 0x7F
                            if best_c == 0 and old_c > 0:
                                best_c = old_c
                        else:
                            best_c = old_c
                        new_e4[r * n_blk + b] = best_c
                        s1 = pm._E4M3_TABLE[best_c] * t_scale
                        for i in range(16):
                            hw = h_damp[b * 16 + i]
                            err1 += hw * (w_ref[o_off + i] - u16[i] * s1) ** 2
                new_sc = (base_sc[:4] + bytes(new_e4)) if nv_hdr_in_scales else bytes(new_e4)
                snr0 = 10.0 * math.log10(sig / max(err0, 1e-30))
                snr1 = 10.0 * math.log10(sig / max(err1, 1e-30))
                dtype_out = SIOQ_SCALE_DTYPE_RAW if nv_hdr_in_scales else SIOQ_SCALE_DTYPE_E4M3
            patches_py.append((name.encode("utf-8"), int(desc.tier), int(desc.scale_mode), dtype_out, base_crc, new_sc))
            rep_entry: Dict[str, Any] = {
                "name": name,
                "scale_bytes": len(new_sc),
                "snr_before_db": round(snr0, 4),
                "snr_after_db": round(snr1, 4),
                "delta_db": round(snr1 - snr0, 4),
            }
            if kl_info:
                rep_entry.update(kl_info)
            reports.append(rep_entry)

        if not patches_py:
            raise ValueError("No healable POP25 trellis tensors found matching reference safetensors")

        c_patches = (SioqScaleOverlayPatch * len(patches_py))()
        keepalive: List[Any] = []
        for i, (nm_b, tier, sm, dtype_id, base_crc, sc_b) in enumerate(patches_py):
            sc_buf = ctypes.create_string_buffer(sc_b, len(sc_b))
            keepalive.append((nm_b, sc_buf))
            c_patches[i] = SioqScaleOverlayPatch(
                name=nm_b,
                expected_tier=tier,
                expected_scale_mode=sm,
                scale_dtype=dtype_id,
                expected_base_scale_crc32=base_crc,
                scales=ctypes.cast(sc_buf, ctypes.c_void_p),
                scale_bytes=len(sc_b),
            )

        out_p = Path(out_overlay_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        rc = lib.sioq_scale_overlay_write(
            str(out_p).encode("utf-8"),
            wt_sha,
            src_sha,
            ctypes.c_uint32(SIOQ_SCALE_OVERLAY_FLAG_REQUIRE_BASE_CRC),
            c_patches,
            ctypes.c_uint32(len(patches_py)),
        )
        if rc != 0:
            raise RuntimeError(f"sioq_scale_overlay_write failed: {rc}")

        # Fail-closed verification against base container
        ov = ctypes.c_void_p()
        rc = lib.sioq_scale_overlay_open(str(out_p).encode("utf-8"), ctypes.byref(ov))
        if rc != 0:
            raise RuntimeError(f"sioq_scale_overlay_open failed: {rc}")
        try:
            rc = lib.sioq_scale_overlay_validate_against(ov, reader)
            if rc != 0:
                raise RuntimeError(f"sioq_scale_overlay_validate_against failed: {rc}")
        finally:
            lib.sioq_scale_overlay_close(ov)

        res = {
            "base_dir": str(base_dir),
            "overlay_path": str(out_p),
            "overlay_bytes": out_p.stat().st_size,
            "target_weights_sha256": bytes(wt_sha).hex(),
            "patched_tensors": len(reports),
            "verified": True,
            "tensors": reports,
        }
        if not quiet:
            avg_gain = sum(r["delta_db"] for r in reports) / len(reports)
            print(
                f"[SiOQ Scale Heal] Wrote {out_p} ({res['overlay_bytes']} B, {len(reports)} tensors, "
                f"mean_delta={avg_gain:+.4f} dB, verified=True)"
            )
        return res
    finally:
        lib.sioq_reader_close(reader)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="SiOQ v0.9.1 Scale-Only Calibration Sidecar Healer (.sioq-scales)")
    ap.add_argument("--base", required=True, help="Base .sioq directory")
    ap.add_argument("--ref", required=True, help="Reference BF16/FP32 safetensors file or directory")
    ap.add_argument("--out", required=True, help="Output .sioq-scales sidecar file")
    ap.add_argument("--h-diag-json", default=None, help="Optional JSON mapping tensor_name -> h_diag[cols] floats")
    ap.add_argument("--mode", choices=("mse", "kl", "e2e-logit-kl"), default="mse", help="Scale healing objective: mse, kl (local), or e2e-logit-kl (v0.9.6 W3)")
    ap.add_argument("--calib-x-json", default=None, help="Optional JSON mapping tensor_name -> [[x_0..x_{K-1}], ...] for --mode kl")
    ap.add_argument("--steps", type=int, default=96, help="Optimizer steps for --mode e2e-logit-kl")
    ap.add_argument("--lib", default=None)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    if args.mode == "e2e-logit-kl":
        import sioq_calibrate_logit_kl as clk
        return clk.main([
            "--base", args.base,
            "--emit-scale-overlay", args.out,
            "--no-train-rmsnorm",
            "--steps", str(args.steps),
            *(["--lib", args.lib] if args.lib else []),
        ])

    h_diag = json.loads(Path(args.h_diag_json).read_text(encoding="utf-8")) if args.h_diag_json else None
    calib_x = json.loads(Path(args.calib_x_json).read_text(encoding="utf-8")) if args.calib_x_json else None
    heal_sioq_scales(
        args.base, args.ref, args.out, h_diag_by_tensor=h_diag, lib_path=args.lib, quiet=args.quiet,
        mode=args.mode, calib_x_by_tensor=calib_x,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
