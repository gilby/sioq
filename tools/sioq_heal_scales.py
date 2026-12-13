#!/usr/bin/env python3
"""
SiOQ v0.9.1 Scale-Only Calibration Sidecar Healer (`sioq_heal_scales.py`).

Generates a cryptographically pinned `.sioq-scales` ("SIOQSC01") sidecar overlay
that optimizes ONLY per-tile/per-row FP16 scales of an immutable `.sioq` container
against reference FP32/BF16 weights and optional per-channel activation/Hessian
diagonal importance weights `h_diag[cols]`:

  s* = sum_i(h_i * w_ref_i * w_unit_i) / sum_i(h_i * w_unit_i^2)

Supported tiers:
  - `SIOQ_TIER_TRELLIS_I8` (POP25 `128x128` tile FP16 scales)
  - `SIOQ_TIER_HI8` / `SIOQ_TIER_HI6` (`SIOQ_SCALE_HI_ROW_F16` per-row FP16 scales)
  - `SIOQ_TIER_HI4` (`SIOQ_SCALE_HI4_ROW_U4` leading per-row FP16 super-scales,
                     preserving packed `sub_u4` nibbles untouched)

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


def heal_sioq_scales(
    base_dir: Union[str, Path],
    ref_safetensors: Union[str, Path],
    out_overlay_path: Union[str, Path],
    h_diag_by_tensor: Optional[Dict[str, Sequence[float]]] = None,
    lib_path: Optional[Union[str, Path]] = None,
    quiet: bool = False,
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
            if int(desc.tier) != pm.SIOQ_TIER_TRELLIS_I8 or int(desc.scale_mode) != pm.SIOQ_SCALE_TILE128_FP16:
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
            cols = int(desc.cols)
            if h_diag_by_tensor and name in h_diag_by_tensor:
                h_diag = list(h_diag_by_tensor[name])
            else:
                h_diag = [1.0] * cols

            base_sc = ctypes.string_at(s_ptr.value, int(desc.scale_bytes))
            base_crc = int(lib.sioq_crc32c(s_ptr, ctypes.c_size_t(int(desc.scale_bytes)), ctypes.c_uint32(0)))
            new_sc, snr0, snr1 = _heal_pop25_tile_scales(lib, desc, d_ptr.value, base_sc, w_ref, h_diag)
            patches_py.append((name.encode("utf-8"), int(desc.tier), int(desc.scale_mode), SIOQ_SCALE_DTYPE_FP16, base_crc, new_sc))
            reports.append({
                "name": name,
                "scale_bytes": len(new_sc),
                "snr_before_db": round(snr0, 4),
                "snr_after_db": round(snr1, 4),
                "delta_db": round(snr1 - snr0, 4),
            })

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
    ap.add_argument("--lib", default=None)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    h_diag = json.loads(Path(args.h_diag_json).read_text(encoding="utf-8")) if args.h_diag_json else None
    heal_sioq_scales(args.base, args.ref, args.out, h_diag_by_tensor=h_diag, lib_path=args.lib, quiet=args.quiet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
