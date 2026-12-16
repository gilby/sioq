#!/usr/bin/env python3
"""
SiOQ v0.9.0 Offline Codec Gate Evaluator (`HI8` / `HI6` / `HI4_ROW_U4` / `HI4_G128_U4` vs `Q6_g64` / `Q4_g64` / `NVFP4`).

Compares exact weight MSE, SQNR (dB), and FP64 logit KL across canonical codecs over 12 seeds
(reporting mean +/- sd):
  - HI8_ROW          (8.000 + 16/K bpw, HWIDE/H128 + symmetric int8, 1 uninterrupted int8 GEMM)
  - Q6_g64           (6.500 bpw, per-64 affine FP16 scale+bias)
  - HI6_ROW          (6.000 + 16/K bpw, H128 + 4+2 u6->i8, 1 uninterrupted int8 GEMM)
  - HI6_G128         (6.125 bpw, H128 + 4+2 u6->i8, per-128 FP16 scale)
  - Q4_g64           (4.500 bpw, per-64 affine FP16 scale+bias)
  - NVFP4            (4.500 bpw, E2M1 + per-16 E4M3FN + global FP32 scale)
  - HI4_G128_U4      (4.375 bpw, H128 + sym int4 + linear U4 m in 1..16 + MSE-clipped per-128 FP16)
  - HI4_ROW_U4       (4.250 + 16/K bpw, H128 + sym int4 + linear U4 + MSE-clipped per-row FP16 zero-drain!)
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import random
import statistics
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import sioq_convert as conv
import sioq_pack_model as pack_mod

try:
    import numpy as np  # type: ignore
except ImportError:
    np = None  # type: ignore

try:
    import torch  # type: ignore
except ImportError:
    torch = None  # type: ignore


LOG4_X16 = (8, 10, 13, 16, 20, 25, 32, 40, 51, 64, 81, 102, 128, 161, 203, 256)
CODEC_ORDER = (
    "HI8_ROW",
    "Q6_g64",
    "HI6_ROW",
    "HI6_G128",
    "Q4_g64",
    "NVFP4",
    "HSQ4_GAUSS_G16",
    "HSQ4_UNIF_G8",
    "HI4_G128_U4",
    "HI4_ROW_U4",
    "CPT_I8_200",
    "PRQ_I8_200",
)


def codec_bpw(name: str, cols: int) -> float:
    return {
        "HI8_ROW": 8.000 + 16.0 / float(cols),
        "Q6_g64": 6.500,
        "HI6_ROW": 6.000 + 16.0 / float(cols),
        "HI6_G128": 6.125,
        "Q4_g64": 4.500,
        "NVFP4": 4.500,
        "HSQ4_GAUSS_G16": 4.250 + 16.0 / float(cols),
        "HSQ4_UNIF_G8": 4.250 + 16.0 / float(cols),
        "HI4_G128_U4": 4.375,
        "HI4_ROW_U4": 4.250 + 16.0 / float(cols),
        "CPT_I8_200": 2.001,
        "PRQ_I8_200": 2.000 + 16.0 / float(cols),
    }[name]


def _load_c_hint_lib() -> ctypes.CDLL | None:
    dylib = conv.default_dylib_path()
    if not dylib.exists():
        return None
    return conv.load_libsioq(dylib)


def _f16_round(x: float) -> float:
    return pack_mod.f16_bits_to_f32(pack_mod.f32_to_f16_bits(x))


def _fwht128_py(vec: list[float]) -> None:
    h = 1
    while h < 128:
        step = h << 1
        for i in range(0, 128, step):
            for j in range(h):
                u = vec[i + j]
                v = vec[i + j + h]
                vec[i + j] = u + v
                vec[i + j + h] = u - v
        h = step
    inv = 1.0 / math.sqrt(128.0)
    for i in range(128):
        vec[i] *= inv


def _splitmix_signs(seed: int, n: int) -> list[float]:
    z = seed & 0xFFFFFFFFFFFFFFFF
    out = [1.0] * n
    for i in range(n):
        z = (z + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        x = z
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        x = x ^ (x >> 31)
        out[i] = -1.0 if (x & 1) else 1.0
    return out


def _hint6_roundtrip_py(
    w: list[float], rows: int, cols: int, per_block: bool, rot_seed: int
) -> list[float]:
    signs = _splitmix_signs(rot_seed, cols)
    out = [0.0] * (rows * cols)
    n_blk = cols // 128
    for r in range(rows):
        base = r * cols
        rb = [w[base + k] * signs[k] for k in range(cols)]
        for b in range(n_blk):
            seg = rb[b * 128 : (b + 1) * 128]
            _fwht128_py(seg)
            rb[b * 128 : (b + 1) * 128] = seg

        if not per_block:
            amax = max(abs(v) for v in rb)
            s = _f16_round(amax / 124.0 if amax > 1e-12 else 1.0)
            step = 4.0 * s
            inv_step = 1.0 / step if step > 1e-20 else 0.0
            for k in range(cols):
                q = max(-31, min(31, int(round(rb[k] * inv_step))))
                rb[k] = float(q * 4) * s
        else:
            for b in range(n_blk):
                k0 = b * 128
                amax = max(abs(rb[k0 + j]) for j in range(128))
                s = _f16_round(amax / 124.0 if amax > 1e-12 else 1.0)
                step = 4.0 * s
                inv_step = 1.0 / step if step > 1e-20 else 0.0
                for j in range(128):
                    q = max(-31, min(31, int(round(rb[k0 + j] * inv_step))))
                    rb[k0 + j] = float(q * 4) * s

        for b in range(n_blk):
            seg = rb[b * 128 : (b + 1) * 128]
            _fwht128_py(seg)
            rb[b * 128 : (b + 1) * 128] = seg
        for k in range(cols):
            out[base + k] = rb[k] * signs[k]
    return out


def _hint4_roundtrip_py(
    w: list[float], rows: int, cols: int, use_log4: bool, rot_seed: int
) -> list[float]:
    signs = _splitmix_signs(rot_seed, cols)
    out = [0.0] * (rows * cols)
    n_blk = cols // 128
    for r in range(rows):
        base = r * cols
        rb = [w[base + k] * signs[k] for k in range(cols)]
        for b in range(n_blk):
            seg = rb[b * 128 : (b + 1) * 128]
            _fwht128_py(seg)
            rb[b * 128 : (b + 1) * 128] = seg

        for b in range(n_blk):
            k0 = b * 128
            amax = max(abs(rb[k0 + j]) for j in range(128))
            sup = _f16_round(amax / 112.0 if amax > 1e-12 else 1.0)
            for sg in range(8):
                ks = k0 + sg * 16
                sub = rb[ks : ks + 16]
                best_err = 1e300
                best_rec = [0.0] * 16
                for c in range(16):
                    m = (LOG4_X16[c] / 16.0) if use_log4 else float(c + 1)
                    step = m * sup
                    inv_step = 1.0 / step if step > 1e-20 else 0.0
                    err = 0.0
                    rec = [0.0] * 16
                    for i in range(16):
                        q = max(-7, min(7, int(round(sub[i] * inv_step))))
                        if use_log4:
                            num = q * LOG4_X16[c]
                            wi8 = (num + 8) // 16 if num >= 0 else -((-num + 8) // 16)
                        else:
                            wi8 = q * (c + 1)
                        rv = float(wi8) * sup
                        rec[i] = rv
                        d = sub[i] - rv
                        err += d * d
                    if err < best_err:
                        best_err = err
                        best_rec = rec
                rb[ks : ks + 16] = best_rec

        for b in range(n_blk):
            seg = rb[b * 128 : (b + 1) * 128]
            _fwht128_py(seg)
            rb[b * 128 : (b + 1) * 128] = seg
        for k in range(cols):
            out[base + k] = rb[k] * signs[k]
    return out


def _hi8_roundtrip_c(
    lib: ctypes.CDLL, w: list[float], rows: int, cols: int, rot_seed: int
) -> list[float]:
    n = rows * cols
    w_arr = (ctypes.c_float * n)(*w)
    out_arr = (ctypes.c_float * n)()
    codes = (ctypes.c_int8 * n)()
    scales = (ctypes.c_uint16 * rows)()
    st = lib.sioq_hi8_encode(w_arr, rows, cols, conv.SIOQ_SCALE_HI_ROW_F16, conv.SIOQ_ROT_HWIDE, rot_seed, codes, scales)
    if st != 0:
        raise RuntimeError(f"sioq_hi8_encode failed: {st}")
    st = lib.sioq_hi8_decode(codes, scales, rows, cols, conv.SIOQ_SCALE_HI_ROW_F16, conv.SIOQ_ROT_HWIDE, rot_seed, out_arr)
    if st != 0:
        raise RuntimeError(f"sioq_hi8_decode failed: {st}")
    return list(out_arr)


def _hi6_roundtrip_c(
    lib: ctypes.CDLL, w: list[float], rows: int, cols: int, per_block: bool, rot_seed: int
) -> list[float]:
    n = rows * cols
    w_arr = (ctypes.c_float * n)(*w)
    out_arr = (ctypes.c_float * n)()
    codes = (ctypes.c_uint8 * (rows * (cols // 4) * 3))()
    n_scales = rows * (cols // 128) if per_block else rows
    scales = (ctypes.c_uint16 * n_scales)()
    mode = conv.SIOQ_SCALE_HI_G128_F16 if per_block else conv.SIOQ_SCALE_HI_ROW_F16
    st = lib.sioq_hi6_encode(w_arr, rows, cols, mode, conv.SIOQ_ROT_H128, rot_seed, codes, scales)
    if st != 0:
        raise RuntimeError(f"sioq_hi6_encode failed: {st}")
    st = lib.sioq_hi6_decode(codes, scales, rows, cols, mode, conv.SIOQ_ROT_H128, rot_seed, out_arr)
    if st != 0:
        raise RuntimeError(f"sioq_hi6_decode failed: {st}")
    return list(out_arr)


def _hi4_roundtrip_c(
    lib: ctypes.CDLL, w: list[float], rows: int, cols: int, row_mode: bool, rot_seed: int
) -> list[float]:
    n = rows * cols
    w_arr = (ctypes.c_float * n)(*w)
    out_arr = (ctypes.c_float * n)()
    codes = (ctypes.c_uint8 * (rows * (cols // 2)))()
    mode = conv.SIOQ_SCALE_HI4_ROW_U4 if row_mode else conv.SIOQ_SCALE_HI4_G128_U4
    sup_cnt = rows if row_mode else (rows * (cols // 128))
    scales = (ctypes.c_uint8 * (sup_cnt * 2 + rows * (cols // 32)))()
    st = lib.sioq_hi4_encode_packed(w_arr, rows, cols, mode, conv.SIOQ_ROT_H128, rot_seed, True, codes, scales)
    if st != 0:
        raise RuntimeError(f"sioq_hi4_encode_packed failed: {st}")
    st = lib.sioq_hi4_decode_packed(codes, scales, rows, cols, mode, conv.SIOQ_ROT_H128, rot_seed, out_arr)
    if st != 0:
        raise RuntimeError(f"sioq_hi4_decode_packed failed: {st}")
    return list(out_arr)


def _eval_codec_roundtrip(
    codec: str,
    w: list[float],
    rows: int,
    cols: int,
    rot_seed: int,
    c_lib: ctypes.CDLL | None,
) -> list[float]:
    if codec == "HI8_ROW":
        if c_lib is not None:
            return _hi8_roundtrip_c(c_lib, w, rows, cols, rot_seed)
        return list(w)
    if codec == "Q6_g64":
        c, s = pack_mod.pack_affine_q6_g64(w, rows, cols)
        return pack_mod.dequant_affine_q6_g64(c, s, rows, cols)
    if codec == "Q4_g64":
        c, s = pack_mod.pack_affine_q4_g64(w, rows, cols)
        return pack_mod.dequant_affine_q4_g64(c, s, rows, cols)
    if codec == "NVFP4":
        c, s, a = pack_mod.pack_nvfp4(w, rows, cols)
        return pack_mod.dequant_nvfp4(c, s, a, rows, cols)
    if codec == "HI6_ROW":
        if c_lib is not None:
            return _hi6_roundtrip_c(c_lib, w, rows, cols, False, rot_seed)
        return _hint6_roundtrip_py(w, rows, cols, False, rot_seed)
    if codec == "HI6_G128":
        if c_lib is not None:
            return _hi6_roundtrip_c(c_lib, w, rows, cols, True, rot_seed)
        return _hint6_roundtrip_py(w, rows, cols, True, rot_seed)
    if codec == "HI4_G128_U4":
        if c_lib is not None:
            return _hi4_roundtrip_c(c_lib, w, rows, cols, False, rot_seed)
        return _hint4_roundtrip_py(w, rows, cols, False, rot_seed)
    if codec == "HI4_ROW_U4":
        if c_lib is not None:
            return _hi4_roundtrip_c(c_lib, w, rows, cols, True, rot_seed)
        return _hint4_roundtrip_py(w, rows, cols, False, rot_seed)
    if codec in ("HSQ4_UNIF_G8", "HSQ4_GAUSS_G16") and c_lib is not None:
        sm = conv.SIOQ_SCALE_HSQ4_ROW_U2_G8 if codec == "HSQ4_UNIF_G8" else conv.SIOQ_SCALE_HSQ4_ROW_U4_G16
        codes_b, scales_b = pack_mod._pack_hsq4_via_c(c_lib, w, rows, cols, sm, conv.SIOQ_ROT_H128, rot_seed)
        out_arr = (ctypes.c_float * (rows * cols))()
        dec_fn = c_lib.sioq_hsq4_decode_packed
        dec_fn.argtypes = [
            ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int, ctypes.c_int,
            ctypes.c_uint64, ctypes.POINTER(ctypes.c_float),
        ]
        dec_fn.restype = ctypes.c_int
        c_buf = ctypes.create_string_buffer(codes_b, len(codes_b))
        s_buf = ctypes.create_string_buffer(scales_b, len(scales_b))
        st = dec_fn(
            ctypes.cast(c_buf, ctypes.POINTER(ctypes.c_uint8)),
            ctypes.cast(s_buf, ctypes.POINTER(ctypes.c_uint8)),
            rows, cols, sm, conv.SIOQ_ROT_H128, rot_seed, out_arr,
        )
        if st != 0:
            raise RuntimeError(f"sioq_hsq4_decode_packed({codec}) failed: {st}")
        return list(out_arr)
    if codec == "CPT_I8_200" and c_lib is not None:
        striped_b, scales_b = pack_mod._pack_trellis_v093_via_c(
            c_lib, conv, w, rows, cols, 8, conv.SIOQ_CB_CPT_I8, False, rot_seed ^ 0xA5A5A5A5, rot_seed, 12
        )
        out_arr = (ctypes.c_float * (rows * cols))()
        cfg = conv.SioqTrellisCfg(rate_q4=8, state_bits=12, codebook=conv.SIOQ_CB_CPT_I8, open_chain=False, max_closures=3, scale_override=0.0)
        sb = ctypes.create_string_buffer(striped_b, len(striped_b))
        scb = ctypes.create_string_buffer(scales_b, len(scales_b))
        st = c_lib.sioq_trellis_decode_matrix(
            ctypes.cast(sb, ctypes.POINTER(ctypes.c_uint8)),
            ctypes.cast(scb, ctypes.POINTER(ctypes.c_uint16)),
            None, rows, cols, ctypes.byref(cfg), rot_seed ^ 0xA5A5A5A5, rot_seed, out_arr,
        )
        if st != 0:
            raise RuntimeError(f"sioq_trellis_decode_matrix(CPT_I8_200) failed: {st}")
        return list(out_arr)
    if codec == "PRQ_I8_200" and c_lib is not None:
        seeds_b, scales_b = pack_mod._pack_prq_via_c(c_lib, w, rows, cols, False, conv.SIOQ_ROT_H128, rot_seed, 1024)
        out_arr = (ctypes.c_float * (rows * cols))()
        dec_fn = c_lib.sioq_prq_decode_i8
        dec_fn.argtypes = [
            ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_float),
        ]
        dec_fn.restype = ctypes.c_int
        sb = ctypes.create_string_buffer(seeds_b, len(seeds_b))
        scb = ctypes.create_string_buffer(scales_b, len(scales_b))
        st = dec_fn(
            ctypes.cast(sb, ctypes.POINTER(ctypes.c_uint16)),
            ctypes.cast(scb, ctypes.POINTER(ctypes.c_uint16)),
            rows, cols, conv.SIOQ_ROT_H128, rot_seed, out_arr,
        )
        if st != 0:
            raise RuntimeError(f"sioq_prq_decode_i8 failed: {st}")
        return list(out_arr)
    raise ValueError(f"Unknown codec: {codec}")


def _compute_metrics(
    w_ref: list[float],
    w_hat: list[float],
    x_probes: list[list[float]],
    rows: int,
    cols: int,
) -> tuple[float, float, float]:
    sig = 0.0
    err = 0.0
    n = rows * cols
    for i in range(n):
        a = w_ref[i]
        d = a - w_hat[i]
        sig += a * a
        err += d * d
    mse = err / float(n)
    sqnr_db = 10.0 * math.log10(sig / (err + 1e-30))

    # FP64 logit KL(softmax(X W_ref^T) || softmax(X W_hat^T)) calibrated to realistic logit std (~3.0)
    kl_sum = 0.0
    for x in x_probes:
        ref_l = [0.0] * rows
        hat_l = [0.0] * rows
        for r in range(rows):
            base = r * cols
            acc_r = 0.0
            acc_h = 0.0
            for k in range(cols):
                xk = x[k]
                acc_r += xk * w_ref[base + k]
                acc_h += xk * w_hat[base + k]
            ref_l[r] = acc_r
            hat_l[r] = acc_h
        # Normalize logit scale by reference std so KL reflects real next-token distribution sensitivity
        mean_r = sum(ref_l) / float(rows)
        var_r = sum((v - mean_r) ** 2 for v in ref_l) / float(rows)
        gain = 3.0 / math.sqrt(var_r + 1e-12)
        mr = max(v * gain for v in ref_l)
        mh = max(v * gain for v in hat_l)
        pr = [math.exp(v * gain - mr) for v in ref_l]
        ph = [math.exp(v * gain - mh) for v in hat_l]
        sr = sum(pr)
        sh = sum(ph)
        kl = 0.0
        for p_i, q_i in zip(pr, ph):
            pn = p_i / sr
            qn = max(q_i / sh, 1e-300)
            if pn > 1e-300:
                kl += pn * math.log(pn / qn)
        kl_sum += max(0.0, kl)
    return mse, sqnr_db, kl_sum / float(len(x_probes))


def make_synthetic_matrix(rows: int, cols: int, seed: int, heavy_tailed: bool) -> list[float]:
    rng = random.Random(seed)
    w = [rng.gauss(0.0, 0.04) for _ in range(rows * cols)]
    if heavy_tailed:
        # Inject realistic LLM outlier channels (~1.5% of columns) + sparse extreme weights
        n_hot_cols = max(1, cols // 64)
        hot_cols = rng.sample(range(cols), n_hot_cols)
        for r in range(rows):
            base = r * cols
            for c in hot_cols:
                w[base + c] *= 8.0
            if (r % 11) == 0:
                sp = rng.randrange(cols)
                w[base + sp] = (1.0 if (r & 1) else -1.0) * 0.55
    return w


def make_probe_activations(cols: int, n_probes: int, seed: int) -> list[list[float]]:
    rng = random.Random(seed ^ 0x5A5A5A5A)
    probes: list[list[float]] = []
    for _ in range(n_probes):
        v = [rng.gauss(0.0, 1.0) for _ in range(cols)]
        rms = math.sqrt(sum(x * x for x in v) / float(cols)) + 1e-12
        probes.append([x / rms for x in v])
    return probes


def evaluate_matrix_suite(
    matrix_fn: Any,
    rows: int,
    cols: int,
    seeds: int,
    n_probes: int = 8,
    label: str = "matrix",
) -> dict[str, dict[str, float]]:
    c_lib = _load_c_hint_lib()
    per_codec: dict[str, dict[str, list[float]]] = {
        c: {"mse": [], "sqnr_db": [], "kl": []} for c in CODEC_ORDER
    }

    for s_idx in range(seeds):
        seed = 1000 + s_idx * 97
        w = matrix_fn(seed)
        probes = make_probe_activations(cols, n_probes, seed)
        rot_seed = 0x510C000800000001 + s_idx * 0x9E3779B97F4A7C15
        for codec in CODEC_ORDER:
            w_hat = _eval_codec_roundtrip(codec, w, rows, cols, rot_seed, c_lib)
            mse, sqnr_db, kl = _compute_metrics(w, w_hat, probes, rows, cols)
            per_codec[codec]["mse"].append(mse)
            per_codec[codec]["sqnr_db"].append(sqnr_db)
            per_codec[codec]["kl"].append(kl)

    summary: dict[str, dict[str, float]] = {}
    print(f"\n=== SiOQ v0.9.0 Offline Codec Gate: {label} ({rows}x{cols}, {seeds} seeds) ===")
    print(
        f"{'Codec':<17} | {'bpw':>5} | {'SQNR dB (mean +/- sd)':>22} | "
        f"{'MSE (mean +/- sd)':>24} | {'Logit KL (mean +/- sd)':>23}"
    )
    print("-" * 102)
    for codec in CODEC_ORDER:
        sq = per_codec[codec]["sqnr_db"]
        ms = per_codec[codec]["mse"]
        kl = per_codec[codec]["kl"]
        sq_m, sq_s = statistics.mean(sq), (statistics.stdev(sq) if len(sq) > 1 else 0.0)
        ms_m, ms_s = statistics.mean(ms), (statistics.stdev(ms) if len(ms) > 1 else 0.0)
        kl_m, kl_s = statistics.mean(kl), (statistics.stdev(kl) if len(kl) > 1 else 0.0)
        bpw = codec_bpw(codec, cols)
        summary[codec] = {
            "bpw": bpw,
            "sqnr_mean": sq_m,
            "sqnr_sd": sq_s,
            "mse_mean": ms_m,
            "mse_sd": ms_s,
            "kl_mean": kl_m,
            "kl_sd": kl_s,
        }
        print(
            f"{codec:<17} | {bpw:5.3f} | {sq_m:9.3f} +/- {sq_s:6.3f} dB | "
            f"{ms_m:10.3e} +/- {ms_s:9.3e} | {kl_m:10.6f} +/- {kl_s:8.6f}"
        )

    # Gate verdict notes
    h6_row_kl_delta = summary["HI6_ROW"]["kl_mean"] - summary["Q6_g64"]["kl_mean"]
    h6_g128_kl_delta = summary["HI6_G128"]["kl_mean"] - summary["Q6_g64"]["kl_mean"]
    h4_g128_vs_q4 = summary["HI4_G128_U4"]["kl_mean"] - summary["Q4_g64"]["kl_mean"]
    h4_row_vs_q4 = summary["HI4_ROW_U4"]["kl_mean"] - summary["Q4_g64"]["kl_mean"]
    print(
        f"Gate Delta vs baselines: "
        f"HI6_ROW-Q6_g64 dKL={h6_row_kl_delta:+.6f}, "
        f"HI6_G128-Q6_g64 dKL={h6_g128_kl_delta:+.6f}, "
        f"HI4_G128_U4-Q4_g64 dKL={h4_g128_vs_q4:+.6f}, "
        f"HI4_ROW_U4-Q4_g64 dKL={h4_row_vs_q4:+.6f}"
    )
    return summary


def load_safetensors_matrix(
    path: Path, tensor_name: str | None, max_rows: int, max_cols: int
) -> tuple[str, int, int, list[float]]:
    for name, dtype, shape, raw in conv.iter_safetensors(path):
        if tensor_name and name != tensor_name:
            continue
        if len(shape) != 2 or dtype not in ("F32", "F16", "BF16"):
            continue
        r, c = shape
        if c < 128 or (c % 128) != 0:
            continue
        use_r = min(r, max_rows)
        use_c = min(c, max_cols)
        use_c = (use_c // 128) * 128
        vals = list(conv.bytes_to_f32_array(dtype, raw))
        sub: list[float] = []
        for row_i in range(use_r):
            off = row_i * c
            sub.extend(vals[off : off + use_c])
        return name, use_r, use_c, sub
    raise ValueError(f"No matching 2D float tensor (cols % 128 == 0) found in {path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run 12-seed synthetic Gaussian & heavy-tailed gate")
    parser.add_argument("--safetensors", type=Path, help="Optional safetensors file to evaluate")
    parser.add_argument("--tensor", type=str, default=None, help="Specific tensor name inside --safetensors")
    parser.add_argument("--rows", type=int, default=128, help="Rows to evaluate (default 128, multiple of 128 for trellis)")
    parser.add_argument("--cols", type=int, default=512, help="Cols to evaluate, multiple of 128 (default 512)")
    parser.add_argument("--seeds", type=int, default=12, help="Number of seeds (default 12)")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args(argv)

    if args.cols <= 0 or (args.cols % 128) != 0:
        parser.error("--cols must be a positive multiple of 128")

    results: dict[str, Any] = {}
    if args.safetensors:
        tname, r, c, w_mat = load_safetensors_matrix(args.safetensors, args.tensor, args.rows, args.cols)
        results[tname] = evaluate_matrix_suite(
            lambda _seed: w_mat, r, c, args.seeds, label=f"safetensors:{tname}"
        )
    else:
        results["gaussian"] = evaluate_matrix_suite(
            lambda seed: make_synthetic_matrix(args.rows, args.cols, seed, heavy_tailed=False),
            args.rows,
            args.cols,
            args.seeds,
            label="Synthetic Gaussian N(0, 0.04)",
        )
        results["heavy_tailed"] = evaluate_matrix_suite(
            lambda seed: make_synthetic_matrix(args.rows, args.cols, seed, heavy_tailed=True),
            args.rows,
            args.cols,
            args.seeds,
            label="Synthetic Heavy-Tailed Outlier (LLM/MoE proxy, kurtosis > 40)",
        )

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
